"""W1-MATURE-V2 unit tests: staged governance, narrow F.4 and selective folding.

Every test is deterministic and offline: semantic model interactions are
replaced by fake clients returning fixed JSON dicts, never a live transport.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.engine.agent_adapters.offline import offline_graph_context
from src.engine.balance.lightweight_loop import LightweightBalanceLoop
from src.engine.detection.redundancy.online_engine import (
    IncrementalUnitDelta,
    OnlineDetectionSession,
)
from src.engine.detection.redundancy.online_governor import (
    OnlineGovernor,
    _PreRegistration,
    _V2_WINDOW_FALLBACK_GUIDANCE,
    _V22_PLACEBO_GUIDANCE,
    _V22_REASON_CODE_FACTUAL_GUIDANCE,
    _V22_WINDOW_FALLBACK_GUIDANCE,
)
from src.engine.detection.redundancy.online_policy import (
    AblationArm,
    InterventionAction,
    OnlinePolicyConfig,
)
from src.engine.detection.redundancy.online_runtime import (
    POLICY_REVISION,
    SemanticRuntime,
    build_governor,
    build_stage25_policy,
)
from src.engine.detection.redundancy.request_detection import RQ1Detector
from src.engine.evaluation.units import agent_message_indices, model_message_id
from src.engine.modeling.metrics.rq4_accounting import TrajectoryLedger
from src.engine.modeling.observation.records import (
    PendingCall,
    ReplayEvent,
    TraceBundle,
)

RUNNER_DIR = Path(__file__).resolve().parents[4] / "tools" / "rq4-runner"
REPO_ROOT = RUNNER_DIR.parents[1]
for _path in (RUNNER_DIR, REPO_ROOT):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

TID = "t"
SCOPE = ("host", "run", "sess", "actor", 0)
ACTOR = "actor-1"
HOST_CAPABILITIES = frozenset(
    {"pre_tool_deny", "prompt_context", "in_flight_cancel"}
)


# -- shared helpers ---------------------------------------------------------


def _event(event_id: str, order: int, kind: str, **kwargs) -> ReplayEvent:
    return ReplayEvent(
        event_id=event_id,
        trace_id=TID,
        order_key=(order,),
        kind=kind,
        **kwargs,
    )


def _prompt(content: str) -> ReplayEvent:
    return _event(
        "prompt",
        0,
        "message",
        role="user",
        origin="human",
        content=content,
        visible_text=content,
    )


def _message_units(trace: TraceBundle) -> dict[str, str]:
    return {
        event_id: model_message_id(trace.trace_id, index)
        for event_id, index in agent_message_indices(
            trace, strict=False
        ).items()
    }


def _session(
    trace: TraceBundle, policy: OnlinePolicyConfig
) -> OnlineDetectionSession:
    return OnlineDetectionSession(
        offline_graph_context(trace),
        session_id=trace.trace_id,
        policy=policy,
        detector=RQ1Detector(mode="structure-only"),
        message_units=_message_units(trace),
    )


def _plain_governor(
    policy: OnlinePolicyConfig,
    *,
    host: str = "dsh",
    audit_jsonl_path: Path | str | None = None,
) -> tuple[OnlineGovernor, OnlineDetectionSession]:
    trace = TraceBundle(
        trace_id=TID,
        source="github",
        channel="test",
        dialect="entire-claude",
        cwd="/repo",
        path_platform="posix",
        calls=(),
        events=(),
    )
    session = OnlineDetectionSession(
        offline_graph_context(trace),
        session_id=trace.trace_id,
        policy=policy,
        detector=RQ1Detector(mode="structure-only"),
        message_units={},
    )
    governor = OnlineGovernor(
        session,
        policy=policy,
        host_capabilities=HOST_CAPABILITIES,
        balance=LightweightBalanceLoop(),
        audit_jsonl_path=audit_jsonl_path,
        scope=(host, "run", TID, ACTOR, 0),
    )
    return governor, session


def _audit_rows(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


# -- V2 staged governance fixtures ------------------------------------------


class _F6ClientStub:
    def __init__(self, responses: list[dict] | None = None, error=None) -> None:
        self._responses = list(responses or [])
        self._error = error
        self.prompts: list[str] = []
        self.calls = 0

    def verify_json(self, prompt: str):
        self.calls += 1
        self.prompts.append(prompt)
        if self._error is not None:
            raise self._error
        if self._responses:
            return dict(self._responses.pop(0))
        return {"verdict": "NO", "reason": "on_track"}


def _v2_policy(**overrides) -> OnlinePolicyConfig:
    defaults = {
        "enable_staged_behavior_governance": True,
        "post_remind_cooldown_turns": 0,
    }
    defaults.update(overrides)
    return OnlinePolicyConfig(**defaults)


def _v2_governor(monkeypatch, policy: OnlinePolicyConfig, client, *, deadline=None):
    trace = TraceBundle(
        trace_id=TID,
        source="github",
        channel="test",
        dialect="entire-claude",
        cwd="/repo",
        path_platform="posix",
        calls=(),
        events=(_prompt("Implement the requested change in src/app.py."),),
    )
    session = _session(trace, policy)
    session.on_lifecycle_event(trace.events[0])
    session.attach_semantics(
        SimpleNamespace(
            f6_client=client,
            deadline=deadline or (lambda: time.monotonic() + 60.0),
        )
    )
    monkeypatch.setattr(
        session,
        "on_post_tool_result",
        lambda event: IncrementalUnitDelta((), (), (), 0.0),
    )
    governor = OnlineGovernor(
        session,
        policy=policy,
        host_capabilities=HOST_CAPABILITIES,
        balance=LightweightBalanceLoop(),
        scope=SCOPE,
    )
    return governor, session


def _post_result(
    governor: OnlineGovernor,
    *,
    index: int,
    batch_id: str | None = None,
    tool_name: str = "Read",
    tool_input: dict | None = None,
    turn_id: str = "turn-1",
    status: str = "success",
    content: str = "ok",
    source_ref: dict | None = None,
):
    args = dict(
        tool_input
        if tool_input is not None
        else {"file_path": f"/repo/src/module_{index}.py"}
    )
    event = _event(
        f"result-{index}",
        index,
        "tool_result",
        call_id=f"call-{index}",
        tool_name_raw=tool_name,
        arguments=args,
        content=content,
        status=status,
        result_status=(
            "complete" if status in {"success", "completed"} else "error"
        ),
        cwd="/repo",
        source_ref=dict(source_ref) if source_ref is not None else {},
        batch_id=batch_id,
    )
    return governor.handle_post_tool_result(
        turn_id=turn_id,
        event=event,
        call_succeeded=status in {"success", "completed"},
        tool_name=tool_name,
        tool_input=args,
        cwd="/repo",
        path_platform="posix",
    )


def _delivered(results) -> list:
    return [
        decision
        for batch in results
        for decision in batch
        if decision is not None and decision.payload is not None
    ]


def _v2_rows(session: OnlineDetectionSession, stage: str) -> list[dict]:
    return [
        row
        for row in session.semantic_evidence
        if row.get("stage") == stage
    ]


def _read_batches(governor: OnlineGovernor, index: int, batches) -> tuple[list, int]:
    results = []
    for batch in batches:
        for offset in range(2):
            index += 1
            results.append(
                _post_result(
                    governor,
                    index=index,
                    batch_id=f"b{batch}",
                    tool_name="Read",
                    tool_input={
                        "file_path": f"/repo/src/mod_{batch}_{offset}.py"
                    },
                )
            )
    return results, index


# -- 1. Window 1 exploration stagnation -------------------------------------


def test_window1_exploration_stagnation_triggers_once_and_delivers(monkeypatch):
    reason = "Start editing src/app.py to implement the requested change now."
    client = _F6ClientStub([{"verdict": "YES", "reason": reason}])
    governor, session = _v2_governor(monkeypatch, _v2_policy(), client)

    results, index = _read_batches(governor, 0, range(1, 10))
    assert client.calls == 1
    delivered = _delivered(results)
    assert len(delivered) == 1
    decision = delivered[0]
    assert decision.hit.subtype.policy_subtype == "E.1"
    assert decision.action is InterventionAction.REMIND_POST
    assert decision.audit.reason_code == "v2_exploration_stagnation"
    assert decision.payload is not None
    assert decision.payload.message == reason

    tracker = governor._v2_progress
    assert "exploration_stagnation" in tracker.window_checked
    assert tracker.semantic_calls_used == 1
    assert tracker.visible_reminders_delivered == 1
    rows = _v2_rows(session, "v2_exploration_stagnation")
    assert len(rows) == 1
    assert rows[0]["outcome"] == "intervene"
    assert rows[0]["hit_subtype"] == "E.1"

    more, index = _read_batches(governor, index, range(10, 16))
    assert client.calls == 1
    assert _delivered(more) == []


def test_window1_no_verdict_seals_without_refiring(monkeypatch):
    client = _F6ClientStub(
        [{"verdict": "NO", "reason": "still gathering core context"}]
    )
    governor, session = _v2_governor(monkeypatch, _v2_policy(), client)

    results, index = _read_batches(governor, 0, range(1, 10))
    assert client.calls == 1
    assert _delivered(results) == []
    tracker = governor._v2_progress
    assert "exploration_stagnation" in tracker.window_checked
    assert tracker.semantic_calls_used == 1
    assert tracker.visible_reminders_delivered == 0
    rows = _v2_rows(session, "v2_exploration_stagnation")
    assert len(rows) == 1
    assert rows[0]["outcome"] == "on_track"

    more, index = _read_batches(governor, index, range(10, 16))
    assert client.calls == 1
    assert _delivered(more) == []


# -- 2. Window 2 non-convergence after Window 1 sealed ----------------------


def test_window2_non_convergence_after_window1_sealed(monkeypatch):
    neutral = (
        "Stop retrying peripheral setup and implement the core deliverable now."
    )
    client = _F6ClientStub(
        [
            {"verdict": "NO", "reason": "still gathering core context"},
            {"verdict": "YES", "reason": neutral},
        ]
    )
    governor, session = _v2_governor(monkeypatch, _v2_policy(), client)

    results, index = _read_batches(governor, 0, range(1, 10))
    assert client.calls == 1

    for batch in range(10, 17):
        index += 1
        if (batch - 10) % 2 == 0:
            tool_name = "pwsh"
            tool_input = {
                "command": (
                    "curl -L https://example.invalid/pkg.tgz -o tmp/pkg.tgz"
                )
            }
        else:
            tool_name = "Write"
            tool_input = {
                "file_path": f"/repo/tmp/scratch_{batch}.py",
                "content": "print('probe')",
            }
        results.append(
            _post_result(
                governor,
                index=index,
                batch_id=f"b{batch}",
                tool_name=tool_name,
                tool_input=tool_input,
            )
        )

    assert client.calls == 2
    delivered = _delivered(results)
    assert len(delivered) == 1
    decision = delivered[0]
    assert decision.hit.subtype.policy_subtype == "E.1"
    assert decision.action is InterventionAction.REMIND_POST
    assert decision.audit.reason_code == "v2_non_convergence"
    assert decision.payload is not None
    assert decision.payload.message == neutral

    tracker = governor._v2_progress
    assert "non_convergence" in tracker.window_checked
    assert tracker.product_edit_count == 0
    assert tracker.semantic_calls_used == 2
    assert tracker.visible_reminders_delivered == 1
    rows = _v2_rows(session, "v2_non_convergence")
    assert len(rows) == 1
    assert rows[0]["outcome"] == "intervene"


# -- 3. Window 3 verification saturation ------------------------------------


def test_window3_verification_saturation_delivers(monkeypatch):
    reason = (
        "The core deliverable is already verified; finalize and report the "
        "result now."
    )
    client = _F6ClientStub([{"verdict": "YES", "reason": reason}])
    governor, session = _v2_governor(monkeypatch, _v2_policy(), client)

    results = [
        _post_result(
            governor,
            index=1,
            batch_id="b1",
            tool_name="Edit",
            tool_input={
                "file_path": "/repo/src/app.py",
                "old_string": "a",
                "new_string": "b",
            },
        )
    ]
    results.append(
        _post_result(
            governor,
            index=2,
            batch_id="b2",
            tool_name="pwsh",
            tool_input={"command": "pytest -q"},
        )
    )
    assert client.calls == 0
    results.append(
        _post_result(
            governor,
            index=3,
            batch_id="b3",
            tool_name="pwsh",
            tool_input={"command": "pytest -q"},
        )
    )
    assert client.calls == 1
    delivered = _delivered(results)
    assert len(delivered) == 1
    decision = delivered[0]
    assert decision.hit.subtype.policy_subtype == "A.1"
    assert decision.action is InterventionAction.REMIND_POST
    assert decision.audit.reason_code == "v2_verification_saturation"
    assert decision.payload is not None
    assert decision.payload.message == reason
    rows = _v2_rows(session, "v2_verification_saturation")
    assert len(rows) == 1
    assert rows[0]["outcome"] == "intervene"
    assert rows[0]["hit_subtype"] == "A.1"


def test_window3_suppressed_by_failed_latest_verification_and_new_edit(
    monkeypatch,
):
    client = _F6ClientStub([{"verdict": "YES", "reason": "unused"}])
    governor, _ = _v2_governor(monkeypatch, _v2_policy(), client)
    results = [
        _post_result(
            governor,
            index=1,
            batch_id="b1",
            tool_name="Edit",
            tool_input={
                "file_path": "/repo/src/app.py",
                "old_string": "a",
                "new_string": "b",
            },
        ),
        _post_result(
            governor,
            index=2,
            batch_id="b2",
            tool_name="pwsh",
            tool_input={"command": "pytest -q"},
        ),
        _post_result(
            governor,
            index=3,
            batch_id="b3",
            tool_name="pwsh",
            tool_input={"command": "eslint ."},
        ),
        _post_result(
            governor,
            index=4,
            batch_id="b4",
            tool_name="pwsh",
            tool_input={"command": "pytest -q"},
            status="error",
        ),
    ]
    assert all(batch == [] for batch in results)
    assert client.calls == 0
    assert "verification_saturation" not in governor._v2_progress.window_checked

    client2 = _F6ClientStub([{"verdict": "YES", "reason": "unused"}])
    governor2, _ = _v2_governor(monkeypatch, _v2_policy(), client2)
    results2 = [
        _post_result(
            governor2,
            index=1,
            batch_id="b1",
            tool_name="Edit",
            tool_input={
                "file_path": "/repo/src/app.py",
                "old_string": "a",
                "new_string": "b",
            },
        ),
        _post_result(
            governor2,
            index=2,
            batch_id="b2",
            tool_name="pwsh",
            tool_input={"command": "pytest -q"},
        ),
        _post_result(
            governor2,
            index=3,
            batch_id="b3",
            tool_name="pwsh",
            tool_input={"command": "eslint ."},
        ),
    ]
    assert client2.calls == 0
    results2.append(
        _post_result(
            governor2,
            index=4,
            batch_id="b4",
            tool_name="Edit",
            tool_input={
                "file_path": "/repo/src/other.py",
                "old_string": "a",
                "new_string": "b",
            },
        )
    )
    assert governor2._v2_progress.product_edit_seq == 2
    results2.append(
        _post_result(
            governor2,
            index=5,
            batch_id="b5",
            tool_name="pwsh",
            tool_input={"command": "pytest -q"},
        )
    )
    assert client2.calls == 0
    assert "verification_saturation" not in (
        governor2._v2_progress.window_checked
    )


def test_v2_verifier_stdout_failure_guard_blocks_window3(monkeypatch):
    output = "FAIL: DECISIONS.md missing\n1 failed"
    client = _F6ClientStub([{"verdict": "YES", "reason": "unused"}])
    governor, _ = _v2_governor(monkeypatch, _v2_policy(), client)
    results = [
        _post_result(
            governor,
            index=1,
            batch_id="b1",
            tool_name="Edit",
            tool_input={
                "file_path": "/repo/src/app.py",
                "old_string": "a",
                "new_string": "b",
            },
        )
    ]
    for index, batch in ((2, "b2"), (3, "b3")):
        results.append(
            _post_result(
                governor,
                index=index,
                batch_id=batch,
                tool_name="pwsh",
                tool_input={"command": "pytest -q"},
                status="completed",
                content=output,
                source_ref={"exit_code": 0},
            )
        )
    assert all(batch == [] for batch in results)
    assert client.calls == 0
    assert (
        "verification_saturation"
        not in governor._v2_progress.window_checked
    )
    history = governor._v2_progress.verify_history
    assert len(history) == 2
    assert all(entry[3] is False for entry in history)
    assert sum(
        1
        for record in governor._v2_progress.batch_records.values()
        if record["has_error"]
    ) == 2


def test_v2_multiline_shell_summary_uses_informative_lines(monkeypatch):
    governor, _ = _v2_governor(
        monkeypatch, _v2_policy(), _F6ClientStub()
    )
    command = (
        "@'\nimport urllib.request\nprint(len(data))\n'@ | python -"
    )
    _post_result(
        governor,
        index=1,
        batch_id="b1",
        tool_name="pwsh",
        tool_input={"command": command},
    )
    summaries = governor._v2_progress.recent_step_summaries
    assert summaries
    assert "import urllib.request" in summaries[-1]
    assert "pwsh '@''" not in summaries[-1]


def test_v2_quoted_regex_only_redirect_is_not_a_product_edit(monkeypatch):
    governor, _ = _v2_governor(
        monkeypatch, _v2_policy(), _F6ClientStub()
    )
    command = "python -c \"import re; print(re.sub(r'<[^>]+>', '', html))\""
    _post_result(
        governor,
        index=1,
        batch_id="b1",
        tool_name="pwsh",
        tool_input={"command": command},
    )
    assert governor._v2_progress.product_edit_count == 0


# -- 4. Sanitizer safety and fail-open --------------------------------------


def test_v2_sanitizer_falls_back_for_unsafe_or_long_guidance():
    sanitize = OnlineGovernor._sanitize_v2_guidance
    long_text = " ".join(f"word{index}" for index in range(1, 24))
    for window, fallback in _V2_WINDOW_FALLBACK_GUIDANCE.items():
        for bad in (
            "Should you edit the file now?",
            "Reduce token usage before editing.",
            "Adjust the policy before editing.",
            "You may spend budget before editing.",
            "The governor suggests editing now.",
            long_text,
        ):
            assert sanitize(bad, window=window) == fallback
        assert (
            sanitize("Edit the core file now.", window=window)
            == "Edit the core file now."
        )


def test_v2_provider_error_fails_open_and_seals_window(monkeypatch):
    client = _F6ClientStub(error=RuntimeError("provider down"))
    governor, session = _v2_governor(monkeypatch, _v2_policy(), client)

    results, index = _read_batches(governor, 0, range(1, 10))
    assert client.calls == 1
    assert _delivered(results) == []
    tracker = governor._v2_progress
    assert "exploration_stagnation" in tracker.window_checked
    assert tracker.semantic_calls_used == 1
    assert tracker.visible_reminders_delivered == 0
    rows = _v2_rows(session, "v2_exploration_stagnation")
    assert len(rows) == 1
    assert rows[0]["outcome"] == "error"
    assert rows[0]["reason"] == "semantic_check_error:RuntimeError"

    more, index = _read_batches(governor, index, range(10, 16))
    assert client.calls == 1
    assert _delivered(more) == []


def _nine_read_batches_single_last(governor: OnlineGovernor) -> list:
    results, index = _read_batches(governor, 0, range(1, 9))
    index += 1
    results.append(
        _post_result(
            governor,
            index=index,
            batch_id="b9",
            tool_name="Read",
            tool_input={"file_path": "/repo/src/mod_9_0.py"},
        )
    )
    return results


def test_v2_missing_client_and_expired_deadline_do_not_mark_checked(
    monkeypatch,
):
    governor, session = _v2_governor(monkeypatch, _v2_policy(), client=None)
    results = _nine_read_batches_single_last(governor)
    assert _delivered(results) == []
    tracker = governor._v2_progress
    assert tracker.semantic_calls_used == 0
    assert "exploration_stagnation" not in tracker.window_checked
    rows = _v2_rows(session, "v2_exploration_stagnation")
    assert len(rows) == 1
    assert rows[0]["outcome"] == "unavailable"
    assert rows[0]["reason"] == "missing_f6_client"

    client = _F6ClientStub([{"verdict": "YES", "reason": "unused"}])
    governor2, session2 = _v2_governor(
        monkeypatch,
        _v2_policy(),
        client,
        deadline=lambda: time.monotonic() - 1.0,
    )
    results2 = _nine_read_batches_single_last(governor2)
    assert client.calls == 0
    assert _delivered(results2) == []
    tracker2 = governor2._v2_progress
    assert tracker2.semantic_calls_used == 0
    assert "exploration_stagnation" not in tracker2.window_checked
    rows2 = _v2_rows(session2, "v2_exploration_stagnation")
    assert len(rows2) == 1
    assert rows2[0]["outcome"] == "timeout"
    assert rows2[0]["reason"] == "semantic_deadline_expired"


# -- 5. Narrow sliding-window F.4 -------------------------------------------


def _f4_narrow_policy(**overrides) -> OnlinePolicyConfig:
    defaults = {
        "f4_guidance_mode": "v3_anchored",
        "f4_narrow_stage2_filter": True,
        "f4_session_cap": 0,
        "f4_repeat_threshold": 3,
    }
    defaults.update(overrides)
    return OnlinePolicyConfig(**defaults)


def _register_attempt(governor: OnlineGovernor, attempt_id: str, command: str):
    governor._pre_registrations[attempt_id] = _PreRegistration(
        attempt_id=attempt_id,
        turn_id="turn-1",
        call_id=f"call-{attempt_id}",
        tool_name="pwsh",
        tool_input={"command": command},
        cwd="/repo",
        path_platform="posix",
        identity=None,
        targets=None,
        generation=0,
        digest="",
        write_epoch=0,
    )


def _record_tracker_batch(governor: OnlineGovernor, batch_key: str) -> None:
    governor._v2_progress.record_step(
        batch_key=batch_key,
        tool_name="read",
        is_write=False,
        is_readonly=True,
        target_path=f"/repo/src/tracker_{batch_key}.py",
        command=None,
        success=True,
        summary="read step",
    )


def test_f4_narrow_suppresses_non_readonly_cleanup_detour():
    governor, _ = _plain_governor(_f4_narrow_policy())
    _register_attempt(
        governor,
        "a1",
        "Remove-Item -Recurse .cache; Get-ChildItem",
    )
    assert (
        governor._f4_suppression_reason("a1")
        == "guide_f4_v2_non_readonly_detour"
    )


def test_f4_narrow_sliding_window_expires_old_detours():
    governor, _ = _plain_governor(_f4_narrow_policy())
    for attempt_id in ("d1", "d2", "d3"):
        _register_attempt(governor, attempt_id, "Get-ChildItem -Force")

    assert (
        governor._f4_suppression_reason("d1")
        == "guide_f4_v2_sliding_window_below_threshold"
    )
    _record_tracker_batch(governor, "b1")
    assert (
        governor._f4_suppression_reason("d2")
        == "guide_f4_v2_sliding_window_below_threshold"
    )
    for batch in range(2, 15):
        _record_tracker_batch(governor, f"b{batch}")
    assert (
        governor._f4_suppression_reason("d3")
        == "guide_f4_v2_sliding_window_below_threshold"
    )
    assert governor._v2_f4_detour_batches["glob"] == [15]


def test_f4_narrow_allows_three_readonly_detours_within_five_batches():
    governor, _ = _plain_governor(_f4_narrow_policy())
    for attempt_id in ("a1", "a2", "a3"):
        _register_attempt(governor, attempt_id, "Get-ChildItem -Force")

    assert (
        governor._f4_suppression_reason("a1")
        == "guide_f4_v2_sliding_window_below_threshold"
    )
    _record_tracker_batch(governor, "b1")
    assert (
        governor._f4_suppression_reason("a2")
        == "guide_f4_v2_sliding_window_below_threshold"
    )
    _record_tracker_batch(governor, "b2")
    assert governor._f4_suppression_reason("a3") is None


def test_f4_narrow_suppresses_any_detour_after_product_edit():
    governor, _ = _plain_governor(_f4_narrow_policy())
    governor._v2_progress.record_step(
        batch_key="edit-1",
        tool_name="edit",
        is_write=True,
        is_readonly=False,
        target_path="/repo/src/app.py",
        command=None,
        success=True,
        summary="edit product file",
    )
    _register_attempt(governor, "a1", "Get-ChildItem -Force")
    assert (
        governor._f4_suppression_reason("a1")
        == "guide_f4_v2_post_edit_suppressed"
    )


# -- 6. Selective append-time narrowing -------------------------------------


def _shaping_governor(tmp_path: Path, monkeypatch, *, selective: bool):
    monkeypatch.delenv("RQ4_NATIVE_ROOT", raising=False)
    monkeypatch.setenv("RQ4_STATE_DIR", str(tmp_path / "state"))
    policy = OnlinePolicyConfig(
        enable_post_execute_folding=True,
        enable_selective_append_narrowing=selective,
        post_execute_fold_threshold_chars=12000,
    )
    audit_path = tmp_path / "audit" / "audit.jsonl"
    governor, _ = _plain_governor(
        policy, audit_jsonl_path=audit_path
    )
    return governor, audit_path


def _long_output() -> str:
    return ("data line " + "x" * 40 + "\n") * 270


def _numbered_dump() -> str:
    return "\n".join(
        f"{index}: code line {index} " + "x" * 40
        for index in range(1, 261)
    )


@pytest.mark.parametrize(
    "tool_name,tool_input",
    [
        ("shell", {"command": "npm test"}),
        ("grep", {"pattern": "ERROR"}),
        ("web_fetch", {"url": "https://example.com/large"}),
    ],
)
def test_selective_append_narrowing_folds_succeeded_large_outputs(
    tmp_path, monkeypatch, tool_name, tool_input
):
    governor, audit_path = _shaping_governor(
        tmp_path, monkeypatch, selective=True
    )
    cwd = tmp_path / "work"
    cwd.mkdir()
    output = _long_output()
    assert len(output) >= 12000

    result = governor.evaluate_post_execute_shaping(
        turn_id="turn-1",
        attempt_id="a1",
        call_id="c1",
        tool_name=tool_name,
        tool_input=tool_input,
        output_text=output,
        is_error=False,
        cwd=str(cwd),
        proof_facts={"exit_code": 0},
    )
    assert result is not None
    assert result["shaping_kind"] == "selective_append_narrowing"
    assert "[TokenGuard deterministic log fold" in result["replacement_content"]
    spill = Path(result["spill_path"])
    assert spill.is_file()
    assert spill.read_text(encoding="utf-8") == output
    assert not spill.resolve().is_relative_to(cwd.resolve())
    rows = _audit_rows(audit_path)
    narrowed = [
        row
        for row in rows
        if row["reason_code"] == "v2_selective_append_narrowed"
    ]
    assert len(narrowed) == 1
    assert narrowed[0]["policy_subtype"] == "F.4"


def test_selective_append_narrowing_skips_failed_outputs(tmp_path, monkeypatch):
    governor, _ = _shaping_governor(tmp_path, monkeypatch, selective=True)
    cwd = tmp_path / "work"
    cwd.mkdir()
    output = _long_output()

    cases = (
        (True, None),
        (False, {"exit_code": 1}),
        (False, {"result": {"exitCode": 1}}),
    )
    for index, (is_error, proof_facts) in enumerate(cases, start=1):
        result = governor.evaluate_post_execute_shaping(
            turn_id=f"turn-{index}",
            attempt_id=f"a{index}",
            call_id=f"c{index}",
            tool_name="shell",
            tool_input={"command": "npm test"},
            output_text=output,
            is_error=is_error,
            cwd=str(cwd),
            proof_facts=proof_facts,
        )
        assert result is None
    assert governor._v3_folded_count == 0
    assert not (tmp_path / "state" / "spills").exists()


@pytest.mark.parametrize(
    "tool_name,tool_input,output_kind",
    [
        ("read", {"file_path": "/repo/src/app.py"}, "long"),
        ("shell", {"command": "cat foo.py"}, "long"),
        ("shell", {"command": "Get-Content CLAUDE.md"}, "long"),
        ("shell", {"command": "Set-Content src/app.py 'x'"}, "long"),
        ("grep", {"pattern": "foo"}, "numbered"),
    ],
)
def test_selective_append_narrowing_rejects_protected_and_source_outputs(
    tmp_path, monkeypatch, tool_name, tool_input, output_kind
):
    governor, _ = _shaping_governor(tmp_path, monkeypatch, selective=True)
    cwd = tmp_path / "work"
    cwd.mkdir()
    output = _long_output() if output_kind == "long" else _numbered_dump()
    assert len(output) >= 12000

    result = governor.evaluate_post_execute_shaping(
        turn_id="turn-1",
        attempt_id="a1",
        call_id="c1",
        tool_name=tool_name,
        tool_input=tool_input,
        output_text=output,
        is_error=False,
        cwd=str(cwd),
        proof_facts={"exit_code": 0},
    )
    assert result is None
    assert governor._v3_folded_count == 0
    assert not (tmp_path / "state" / "spills").exists()


def test_selective_flag_off_preserves_legacy_fold_and_extra_tool_gate(
    tmp_path, monkeypatch
):
    governor, audit_path = _shaping_governor(
        tmp_path, monkeypatch, selective=False
    )
    cwd = tmp_path / "work"
    cwd.mkdir()
    output = _long_output()

    result = governor.evaluate_post_execute_shaping(
        turn_id="turn-1",
        attempt_id="a1",
        call_id="c1",
        tool_name="shell",
        tool_input={"command": "npm test"},
        output_text=output,
        is_error=False,
        cwd=str(cwd),
    )
    assert result is not None
    assert result["shaping_kind"] == "deterministic_log_fold"
    rows = _audit_rows(audit_path)
    assert any(
        row["reason_code"] == "v3_post_execute_folded" for row in rows
    )

    extra = governor.evaluate_post_execute_shaping(
        turn_id="turn-2",
        attempt_id="a2",
        call_id="c2",
        tool_name="web_fetch",
        tool_input={"url": "https://example.com/large"},
        output_text=output,
        is_error=False,
        cwd=str(cwd),
    )
    assert extra is None


# -- 7. W1-MATURE-V2 / W1-MATURE-V2B presets ---------------------------------


def test_w1_mature_v2_preset_fields():
    for variant in ("W1-MATURE-V2", "w1_mature_v2"):
        policy = build_stage25_policy(variant)
        assert policy.stage25_variant == "W1-MATURE-V2"
        assert policy.detect_only is False
        assert policy.enable_f6_online is False
        assert policy.enable_f6_online_llm is False
        assert policy.max_intent_llm_calls_per_run == 0
        assert policy.separate_authorized_and_evidence_scope is True
        assert policy.enable_exploration_drift_semantic is False
        assert policy.enable_staged_behavior_governance is True
        assert policy.staged_max_semantic_calls == 3
        assert policy.staged_max_visible_reminders == 2
        assert policy.f4_narrow_stage2_filter is True
        assert policy.enable_post_execute_folding is False
        assert policy.enable_selective_append_narrowing is False
        assert policy.subtype_actions["E.2"] is InterventionAction.BLOCK_PRE


def test_w1_mature_v2b_preset_fields_inherit_v2_plus_controls():
    for variant in ("W1-MATURE-V2B", "w1_mature_v2b"):
        policy = build_stage25_policy(variant)
        assert policy.stage25_variant == "W1-MATURE-V2B"
        assert policy.detect_only is False
        assert policy.enable_f6_online is False
        assert policy.enable_f6_online_llm is False
        assert policy.max_intent_llm_calls_per_run == 0
        assert policy.separate_authorized_and_evidence_scope is True
        assert policy.enable_exploration_drift_semantic is False
        assert policy.enable_staged_behavior_governance is True
        assert policy.staged_max_semantic_calls == 3
        assert policy.staged_max_visible_reminders == 2
        assert policy.f4_narrow_stage2_filter is True
        assert policy.enable_exact_repeat_pointer_replacement is True
        assert policy.enable_post_execute_folding is True
        assert policy.post_execute_fold_threshold_chars == 12000
        assert policy.enable_selective_append_narrowing is True
        assert policy.subtype_actions["E.2"] is InterventionAction.BLOCK_PRE


class _RuntimeIntentProviderDouble:
    is_available = True
    _model = "deepseek-chat"
    transport = object()


class _RuntimeF6ClientDouble:
    model_id = "deepseek-flash"

    def __init__(self) -> None:
        self.bind_calls: list[dict] = []

    def bind_attempt_sink(self, **kwargs):
        self.bind_calls.append(kwargs)

    def verify_json(self, prompt: str):
        raise AssertionError("offline test must not dispatch verify_json")


def _runtime(policy_revision: str, f6_client) -> SemanticRuntime:
    return SemanticRuntime(
        _RuntimeIntentProviderDouble(),
        f6_client,
        "deepseek-chat",
        "deepseek-flash",
        policy_revision,
        lambda: time.monotonic() + 60.0,
        lambda row: None,
        lambda: "attempt",
        True,
    )


def _ledger() -> TrajectoryLedger:
    return TrajectoryLedger(task_id="task", harness="test", model_id="main")


def test_build_governor_v2_requires_and_binds_f6_client(tmp_path):
    trace = TraceBundle(
        trace_id=TID,
        source="github",
        channel="test",
        dialect="entire-claude",
        cwd="/repo",
        path_platform="posix",
        calls=(),
        events=(_prompt("Implement the requested change in src/app.py."),),
    )
    policy = build_stage25_policy("W1-MATURE-V2")

    with pytest.raises(ValueError, match="capability_unavailable"):
        build_governor(
            scope=SCOPE,
            arm=AblationArm.FULL,
            context=offline_graph_context(trace),
            capabilities=HOST_CAPABILITIES,
            semantic=_runtime(POLICY_REVISION, None),
            ledger=_ledger(),
            audit_path=tmp_path / "audit_missing.jsonl",
            policy_config=policy,
        )

    f6_client = _RuntimeF6ClientDouble()
    governor = build_governor(
        scope=SCOPE,
        arm=AblationArm.FULL,
        context=offline_graph_context(trace),
        capabilities=HOST_CAPABILITIES,
        semantic=_runtime(POLICY_REVISION, f6_client),
        ledger=_ledger(),
        audit_path=tmp_path / "audit_bound.jsonl",
        policy_config=policy,
    )
    assert governor._policy is policy
    assert f6_client.bind_calls
    assert governor._session._f6_sink_router is not None


def test_v2_and_v2b_plan_v3_dsh_dev():
    import stage25_dev_dsh as dsh

    for variant in ("W1-MATURE-V2", "W1-MATURE-V2B"):
        plan = dsh.plan_v3_dsh_dev(variant, tasks=(17, 469))
        assert len(plan) == 2
        assert all(entry.variant == variant for entry in plan)
        assert all(entry.arm == "full" for entry in plan)
        assert all(entry.wave == 5 for entry in plan)


# -- 8. W1-MATURE-V22 presets and controlled-variable controls --------------


_V22_VARIANT_FLAGS = {
    "W1-MATURE-V22": {
        "staged_enable_w1": True,
        "staged_enable_w2": True,
        "staged_enable_w3": True,
        "staged_enable_semantic": True,
        "staged_drop_low_leverage": True,
        "staged_placebo_mode": False,
        "f4_narrow_stage2_filter": False,
    },
    "W1-MATURE-V22-KEEP": {
        "staged_enable_w1": True,
        "staged_enable_w2": True,
        "staged_enable_w3": True,
        "staged_enable_semantic": True,
        "staged_drop_low_leverage": False,
        "staged_placebo_mode": False,
        "f4_narrow_stage2_filter": True,
    },
    "W1-MATURE-V22-NOSEM": {
        "staged_enable_w1": True,
        "staged_enable_w2": True,
        "staged_enable_w3": True,
        "staged_enable_semantic": False,
        "staged_drop_low_leverage": True,
        "staged_placebo_mode": False,
        "f4_narrow_stage2_filter": False,
    },
    "W1-MATURE-V22-W1ONLY": {
        "staged_enable_w1": True,
        "staged_enable_w2": False,
        "staged_enable_w3": False,
        "staged_enable_semantic": True,
        "staged_drop_low_leverage": True,
        "staged_placebo_mode": False,
        "f4_narrow_stage2_filter": False,
    },
    "W1-MATURE-V22-W12": {
        "staged_enable_w1": True,
        "staged_enable_w2": True,
        "staged_enable_w3": False,
        "staged_enable_semantic": True,
        "staged_drop_low_leverage": True,
        "staged_placebo_mode": False,
        "f4_narrow_stage2_filter": False,
    },
    "W1-MATURE-V22-PLACEBO": {
        "staged_enable_w1": True,
        "staged_enable_w2": True,
        "staged_enable_w3": True,
        "staged_enable_semantic": False,
        "staged_drop_low_leverage": True,
        "staged_placebo_mode": True,
        "f4_narrow_stage2_filter": False,
    },
}


@pytest.mark.parametrize(
    "variant,flags", sorted(_V22_VARIANT_FLAGS.items())
)
def test_w1_mature_v22_presets_build_with_expected_flags(variant, flags):
    normalized = variant.lower().replace("-", "_")
    aliases = (
        variant,
        normalized,
        normalized.replace("w1_", "w1", 1),
    )
    for alias in aliases:
        policy = build_stage25_policy(alias)
        assert policy.stage25_variant == variant
        assert policy.detect_only is False
        assert policy.enable_f6_online is False
        assert policy.enable_f6_online_llm is False
        assert policy.max_intent_llm_calls_per_run == 0
        assert policy.separate_authorized_and_evidence_scope is True
        assert policy.enable_exploration_drift_semantic is False
        assert policy.enable_staged_behavior_governance is True
        assert policy.staged_max_semantic_calls == 3
        assert policy.staged_max_visible_reminders == 2
        assert policy.staged_v22_mode is True
        for name, expected in flags.items():
            assert getattr(policy, name) is expected, (alias, name)
        if flags["staged_placebo_mode"]:
            assert all(
                action is InterventionAction.OBSERVE_ONLY
                for action in policy.subtype_actions.values()
            )
            assert policy.enable_f2_chunk_merge_guide is False
            assert policy.enable_stagnation_breaker is False
            assert policy.enable_full_write_patch_guide is False
            assert policy.enable_exploration_drift_semantic is False
            assert policy.f4_narrow_stage2_filter is False
        else:
            assert policy.subtype_actions["E.2"] is InterventionAction.BLOCK_PRE
            assert (
                policy.subtype_actions["F.1"]
                is InterventionAction.GUIDE_POST
            )
            assert (
                policy.subtype_actions["C.2"] is InterventionAction.BLOCK_PRE
            )
            assert (
                policy.subtype_actions["D.1"]
                is InterventionAction.REMIND_POST
            )
            assert (
                policy.subtype_actions["E.1"]
                is InterventionAction.REMIND_POST
            )
        if flags["staged_drop_low_leverage"]:
            assert (
                policy.subtype_actions["F.4"]
                is InterventionAction.OBSERVE_ONLY
            )
            assert (
                policy.subtype_actions["F.2"]
                is InterventionAction.OBSERVE_ONLY
            )
            assert (
                policy.subtype_actions["A.1"]
                is InterventionAction.OBSERVE_ONLY
            )
            assert policy.f4_guidance_mode == "silent"
            assert policy.f4_session_cap == 0
        else:
            assert (
                policy.subtype_actions["F.4"]
                is InterventionAction.GUIDE_POST
            )
            assert (
                policy.subtype_actions["F.2"]
                is InterventionAction.GUIDE_POST
            )
            assert (
                policy.subtype_actions["A.1"]
                is InterventionAction.BLOCK_PRE
            )
            assert policy.f4_guidance_mode == "v3_anchored"
            assert policy.f4_session_cap == 1


def _v22_repeated_read_batches(
    governor: OnlineGovernor, index: int, batches
) -> tuple[list, int]:
    results = []
    for batch in batches:
        for offset in range(2):
            index += 1
            results.append(
                _post_result(
                    governor,
                    index=index,
                    batch_id=f"b{batch}",
                    tool_name="Read",
                    tool_input={"file_path": "/repo/src/app.py"},
                )
            )
    return results, index


def _v22_retry_batches(governor: OnlineGovernor, batches) -> list:
    results = []
    for batch in batches:
        if batch % 2 == 0:
            tool_name = "pwsh"
            tool_input = {
                "command": (
                    "curl -L https://example.invalid/pkg.tgz -o tmp/pkg.tgz"
                )
            }
        else:
            tool_name = "Write"
            tool_input = {
                "file_path": f"/repo/tmp/scratch_{batch}.py",
                "content": "print('probe')",
            }
        results.append(
            _post_result(
                governor,
                index=batch,
                batch_id=f"b{batch}",
                tool_name=tool_name,
                tool_input=tool_input,
            )
        )
    return results


def test_w1_mature_v22_drops_low_leverage_and_delivers_window3(monkeypatch):
    policy = build_stage25_policy("W1-MATURE-V22")
    assert policy.staged_drop_low_leverage is True
    assert policy.f4_narrow_stage2_filter is False
    assert policy.subtype_actions["F.4"] is InterventionAction.OBSERVE_ONLY
    assert policy.subtype_actions["F.2"] is InterventionAction.OBSERVE_ONLY
    assert policy.subtype_actions["A.1"] is InterventionAction.OBSERVE_ONLY
    assert policy.subtype_actions["E.2"] is InterventionAction.BLOCK_PRE
    assert policy.f4_guidance_mode == "silent"
    assert policy.f4_session_cap == 0

    reason = (
        "Current changes already passed verification; deliver the final "
        "answer now."
    )
    client = _F6ClientStub([{"verdict": "YES", "reason": reason}])
    governor, session = _v2_governor(monkeypatch, policy, client)
    results = [
        _post_result(
            governor,
            index=1,
            batch_id="b1",
            tool_name="Edit",
            tool_input={
                "file_path": "/repo/src/app.py",
                "old_string": "a",
                "new_string": "b",
            },
        ),
        _post_result(
            governor,
            index=2,
            batch_id="b2",
            tool_name="pwsh",
            tool_input={"command": "pytest -q"},
        ),
    ]
    assert client.calls == 0
    results.append(
        _post_result(
            governor,
            index=3,
            batch_id="b3",
            tool_name="pwsh",
            tool_input={"command": "pytest -q"},
        )
    )
    assert client.calls == 1
    delivered = _delivered(results)
    assert len(delivered) == 1
    decision = delivered[0]
    assert decision.hit.subtype.policy_subtype == "A.1"
    assert decision.action is InterventionAction.REMIND_POST
    assert decision.audit.reason_code == "v22_verification_repeat"
    expected = _V22_REASON_CODE_FACTUAL_GUIDANCE[
        "v22_verification_repeat"
    ]
    assert decision.payload is not None
    assert decision.payload.message == expected

    tracker = governor._v2_progress
    assert tracker.v22_mode is True
    assert "verification_saturation" in tracker.window_checked
    assert tracker.semantic_calls_used == 1
    assert tracker.visible_reminders_delivered == 0
    assert governor._v22_candidate_checks == 1
    assert governor._v22_physical_semantic_requests == 1
    assert governor._v22_proposals_emitted == 1
    assert governor._v22_visible_receipts_confirmed == 0
    assert (
        decision.payload.delivery_id
        in governor._v22_pending_staged_deliveries
    )
    rows = _v2_rows(session, "v2_verification_saturation")
    assert len(rows) == 1
    assert rows[0]["outcome"] == "intervene"
    assert rows[0]["hit_subtype"] == "A.1"
    assert rows[0]["reason"] == expected
    assert rows[0]["raw_reason"] == reason
    assert rows[0]["candidate_checks"] == 1
    assert rows[0]["physical_semantic_requests"] == 1
    assert rows[0]["proposals_emitted"] == 0
    assert rows[0]["visible_receipts_confirmed"] == 0
    assert governor.ack(
        decision.payload.delivery_id,
        stage="model_visible",
        evidence_id="ev-w3",
    ) is True
    assert tracker.visible_reminders_delivered == 1
    assert governor._v22_visible_receipts_confirmed == 1
    assert not governor._v22_pending_staged_deliveries


def test_w1_mature_v22_keep_retains_actions_and_matches_tracker(monkeypatch):
    keep_policy = build_stage25_policy("W1-MATURE-V22-KEEP")
    assert keep_policy.staged_drop_low_leverage is False
    assert keep_policy.f4_narrow_stage2_filter is True
    assert keep_policy.subtype_actions["F.4"] is InterventionAction.GUIDE_POST
    assert keep_policy.subtype_actions["F.2"] is InterventionAction.GUIDE_POST
    assert keep_policy.subtype_actions["A.1"] is InterventionAction.BLOCK_PRE
    assert keep_policy.subtype_actions["E.2"] is InterventionAction.BLOCK_PRE
    assert keep_policy.f4_guidance_mode == "v3_anchored"
    assert keep_policy.f4_session_cap == 1

    governor_keep, _ = _v2_governor(
        monkeypatch, keep_policy, _F6ClientStub()
    )
    governor_v22, _ = _v2_governor(
        monkeypatch,
        build_stage25_policy("W1-MATURE-V22"),
        _F6ClientStub(),
    )
    tracker_fields = (
        "max_semantic_calls",
        "max_visible_reminders",
        "min_batches_between_checks",
        "v22_mode",
        "enable_w1",
        "enable_w2",
        "enable_w3",
    )
    keep_settings = {
        name: getattr(governor_keep._v2_progress, name)
        for name in tracker_fields
    }
    v22_settings = {
        name: getattr(governor_v22._v2_progress, name)
        for name in tracker_fields
    }
    assert keep_settings == v22_settings
    assert keep_settings == {
        "max_semantic_calls": 3,
        "max_visible_reminders": 2,
        "min_batches_between_checks": 5,
        "v22_mode": True,
        "enable_w1": True,
        "enable_w2": True,
        "enable_w3": True,
    }


def test_w1_mature_v22_nosem_delivers_fact_only_without_llm(monkeypatch):
    policy = build_stage25_policy("W1-MATURE-V22-NOSEM")
    assert policy.staged_enable_semantic is False
    assert policy.staged_placebo_mode is False
    client = _F6ClientStub(
        [{"verdict": "YES", "reason": "semantic model must not be called"}]
    )
    governor, session = _v2_governor(monkeypatch, policy, client)
    results, _ = _v22_repeated_read_batches(governor, 0, range(1, 10))
    assert client.calls == 0
    delivered = _delivered(results)
    assert len(delivered) == 1
    decision = delivered[0]
    expected = _V22_WINDOW_FALLBACK_GUIDANCE["exploration_stagnation"]
    assert decision.hit.subtype.policy_subtype == "E.1"
    assert decision.action is InterventionAction.REMIND_POST
    assert decision.audit.reason_code == "v22_exploration_stagnation"
    assert decision.payload is not None
    assert decision.payload.message == expected

    tracker = governor._v2_progress
    assert tracker.semantic_calls_used == 0
    assert governor._v22_physical_semantic_requests == 0
    assert governor._v22_candidate_checks == 1
    assert governor._v22_proposals_emitted == 1
    assert tracker.visible_reminders_delivered == 0
    assert governor._v22_visible_receipts_confirmed == 0
    assert (
        decision.payload.delivery_id
        in governor._v22_pending_staged_deliveries
    )
    rows = _v2_rows(session, "v2_exploration_stagnation")
    assert len(rows) == 1
    assert rows[0]["outcome"] == "rule_only_intervene"
    assert rows[0]["reason"] == expected
    assert rows[0]["hit_subtype"] == "E.1"
    assert rows[0]["semantic_disabled"] is True
    assert rows[0]["candidate_checks"] == 1
    assert rows[0]["physical_semantic_requests"] == 0
    assert rows[0]["proposals_emitted"] == 0
    assert rows[0]["visible_receipts_confirmed"] == 0
    assert "exploration_stagnation" in tracker.window_checked
    assert governor.ack(
        decision.payload.delivery_id,
        stage="model_visible",
        evidence_id="ev-nosem",
    ) is True
    assert tracker.semantic_calls_used == 0
    assert governor._v22_physical_semantic_requests == 0
    assert governor._v22_candidate_checks == 1
    assert governor._v22_proposals_emitted == 1
    assert tracker.visible_reminders_delivered == 1
    assert governor._v22_visible_receipts_confirmed == 1
    assert not governor._v22_pending_staged_deliveries


@pytest.mark.parametrize(
    "variant",
    ["W1-MATURE-V22-NOSEM", "W1-MATURE-V22-PLACEBO"],
)
def test_v22_nosem_and_placebo_build_without_f6_client(tmp_path, variant):
    trace = TraceBundle(
        trace_id=TID,
        source="github",
        channel="test",
        dialect="entire-claude",
        cwd="/repo",
        path_platform="posix",
        calls=(),
        events=(_prompt("Implement the requested change in src/app.py."),),
    )
    policy = build_stage25_policy(variant)
    governor = build_governor(
        scope=SCOPE,
        arm=AblationArm.FULL,
        context=offline_graph_context(trace),
        capabilities=HOST_CAPABILITIES,
        semantic=_runtime(POLICY_REVISION, None),
        ledger=_ledger(),
        audit_path=tmp_path / f"audit_{variant}.jsonl",
        policy_config=policy,
    )
    assert governor._policy is policy
    assert governor._session._f6_sink_router is None


def test_w1_mature_v22_w1only_isolates_exploration_window(monkeypatch):
    policy = build_stage25_policy("W1-MATURE-V22-W1ONLY")
    assert policy.staged_enable_w1 is True
    assert policy.staged_enable_w2 is False
    assert policy.staged_enable_w3 is False

    reason = "Proceed with the concrete plan now."
    client = _F6ClientStub([{"verdict": "YES", "reason": reason}])
    governor, _ = _v2_governor(monkeypatch, policy, client)
    results, _ = _v22_repeated_read_batches(governor, 0, range(1, 10))
    assert client.calls == 1
    delivered = _delivered(results)
    assert len(delivered) == 1
    expected = _V22_WINDOW_FALLBACK_GUIDANCE["exploration_stagnation"]
    assert delivered[0].hit.subtype.policy_subtype == "E.1"
    assert delivered[0].action is InterventionAction.REMIND_POST
    assert delivered[0].audit.reason_code == "v22_exploration_stagnation"
    assert delivered[0].payload is not None
    assert delivered[0].payload.message == expected

    client_w3 = _F6ClientStub([{"verdict": "YES", "reason": "unused"}])
    governor_w3, _ = _v2_governor(monkeypatch, policy, client_w3)
    results_w3 = [
        _post_result(
            governor_w3,
            index=1,
            batch_id="b1",
            tool_name="Edit",
            tool_input={
                "file_path": "/repo/src/app.py",
                "old_string": "a",
                "new_string": "b",
            },
        ),
        _post_result(
            governor_w3,
            index=2,
            batch_id="b2",
            tool_name="pwsh",
            tool_input={"command": "pytest -q"},
        ),
        _post_result(
            governor_w3,
            index=3,
            batch_id="b3",
            tool_name="pwsh",
            tool_input={"command": "pytest -q"},
        ),
    ]
    assert client_w3.calls == 0
    assert _delivered(results_w3) == []
    assert governor_w3._v2_progress.window_checked == set()

    client_w2 = _F6ClientStub([{"verdict": "YES", "reason": "unused"}])
    governor_w2, _ = _v2_governor(monkeypatch, policy, client_w2)
    results_w2 = _v22_retry_batches(governor_w2, range(1, 14))
    assert client_w2.calls == 0
    assert _delivered(results_w2) == []
    assert governor_w2._v2_progress.window_checked == set()


def test_w1_mature_v22_w12_isolates_window1_and_window2(monkeypatch):
    policy = build_stage25_policy("W1-MATURE-V22-W12")
    assert policy.staged_enable_w1 is True
    assert policy.staged_enable_w2 is True
    assert policy.staged_enable_w3 is False

    reason = "Refocus on the core deliverable now."
    client_w2 = _F6ClientStub([{"verdict": "YES", "reason": reason}])
    governor_w2, session_w2 = _v2_governor(monkeypatch, policy, client_w2)
    results_w2 = _v22_retry_batches(governor_w2, range(1, 14))
    assert client_w2.calls == 1
    delivered = _delivered(results_w2)
    assert len(delivered) == 1
    decision = delivered[0]
    assert decision.hit.subtype.policy_subtype == "E.1"
    assert decision.action is InterventionAction.REMIND_POST
    assert decision.audit.reason_code == "v22_non_convergence"
    assert decision.payload is not None
    assert decision.payload.message == _V22_WINDOW_FALLBACK_GUIDANCE[
        "non_convergence"
    ]
    rows = _v2_rows(session_w2, "v2_non_convergence")
    assert len(rows) == 1
    assert rows[0]["outcome"] == "intervene"
    assert rows[0]["reason"] == _V22_WINDOW_FALLBACK_GUIDANCE[
        "non_convergence"
    ]
    assert rows[0]["raw_reason"] == reason

    client_w3 = _F6ClientStub([{"verdict": "YES", "reason": "unused"}])
    governor_w3, _ = _v2_governor(monkeypatch, policy, client_w3)
    results_w3 = [
        _post_result(
            governor_w3,
            index=1,
            batch_id="b1",
            tool_name="Edit",
            tool_input={
                "file_path": "/repo/src/app.py",
                "old_string": "a",
                "new_string": "b",
            },
        ),
        _post_result(
            governor_w3,
            index=2,
            batch_id="b2",
            tool_name="pwsh",
            tool_input={"command": "pytest -q"},
        ),
        _post_result(
            governor_w3,
            index=3,
            batch_id="b3",
            tool_name="pwsh",
            tool_input={"command": "pytest -q"},
        ),
    ]
    assert client_w3.calls == 0
    assert _delivered(results_w3) == []
    assert governor_w3._v2_progress.window_checked == set()

    client_w1 = _F6ClientStub(
        [{"verdict": "YES", "reason": "Proceed with the concrete plan now."}]
    )
    governor_w1, _ = _v2_governor(monkeypatch, policy, client_w1)
    results_w1, _ = _v22_repeated_read_batches(
        governor_w1, 0, range(1, 10)
    )
    assert client_w1.calls == 1
    delivered_w1 = _delivered(results_w1)
    assert len(delivered_w1) == 1
    assert (
        delivered_w1[0].audit.reason_code == "v22_exploration_stagnation"
    )
    assert delivered_w1[0].payload is not None
    assert delivered_w1[0].payload.message == (
        _V22_WINDOW_FALLBACK_GUIDANCE["exploration_stagnation"]
    )


def test_w1_mature_v22_placebo_emits_only_at_batches_10_and_22(monkeypatch):
    policy = build_stage25_policy("W1-MATURE-V22-PLACEBO")
    assert policy.staged_placebo_mode is True
    assert policy.staged_enable_semantic is False
    client = _F6ClientStub([{"verdict": "YES", "reason": "unused"}])
    governor, session = _v2_governor(monkeypatch, policy, client)
    results = []
    for batch in range(1, 23):
        results.append(
            _post_result(
                governor,
                index=batch,
                batch_id=f"b{batch}",
                tool_name="Read",
                tool_input={"file_path": f"/repo/src/placebo_{batch}.py"},
            )
        )
    assert client.calls == 0
    delivered_batches = [
        batch
        for batch, result in enumerate(results, start=1)
        if _delivered([result])
    ]
    assert delivered_batches == [10, 22]
    delivered = _delivered(results)
    assert len(delivered) == 2
    for decision in delivered:
        assert decision.hit.subtype.policy_subtype == "E.1"
        assert decision.action is InterventionAction.REMIND_POST
        assert decision.audit.reason_code == "v22_placebo_checkpoint"
        assert decision.payload is not None
        assert decision.payload.message == _V22_PLACEBO_GUIDANCE
    assert governor._v22_placebo_emitted_batches == {10, 22}
    assert governor._v2_progress.window_checked == set()
    assert not session.semantic_evidence


def _v22_scenario_results(monkeypatch, variant, scenario):
    policy = build_stage25_policy(variant)
    client = _F6ClientStub(
        [{"verdict": "YES", "reason": "Remove this raw wording entirely."}]
    )
    governor, session = _v2_governor(monkeypatch, policy, client)
    if scenario == "w1":
        results, _ = _v22_repeated_read_batches(governor, 0, range(1, 10))
    elif scenario == "w2":
        results = _v22_retry_batches(governor, range(1, 14))
    elif scenario == "w3a":
        results = [
            _post_result(
                governor,
                index=1,
                batch_id="b1",
                tool_name="Edit",
                tool_input={
                    "file_path": "/repo/src/app.py",
                    "old_string": "a",
                    "new_string": "b",
                },
            ),
            _post_result(
                governor,
                index=2,
                batch_id="b2",
                tool_name="pwsh",
                tool_input={"command": "pytest -q"},
            ),
            _post_result(
                governor,
                index=3,
                batch_id="b3",
                tool_name="pwsh",
                tool_input={"command": "pytest -q"},
            ),
        ]
    else:
        assert scenario == "w3b"
        results = [
            _post_result(
                governor,
                index=1,
                batch_id="b1",
                tool_name="Edit",
                tool_input={
                    "file_path": "/repo/src/app.py",
                    "old_string": "a",
                    "new_string": "b",
                },
            ),
            _post_result(
                governor,
                index=2,
                batch_id="b2",
                tool_name="pwsh",
                tool_input={"command": "pytest -q"},
            ),
        ]
        for offset in range(3):
            results.append(
                _post_result(
                    governor,
                    index=3 + offset,
                    batch_id=f"b{3 + offset}",
                    tool_name="Read",
                    tool_input={
                        "file_path": f"/repo/src/check_{offset}.py"
                    },
                )
            )
    return results, client, session


@pytest.mark.parametrize(
    "scenario,expected_reason,expected_message",
    [
        (
            "w1",
            "v22_exploration_stagnation",
            _V22_WINDOW_FALLBACK_GUIDANCE["exploration_stagnation"],
        ),
        (
            "w2",
            "v22_non_convergence",
            _V22_WINDOW_FALLBACK_GUIDANCE["non_convergence"],
        ),
        (
            "w3a",
            "v22_verification_repeat",
            _V22_REASON_CODE_FACTUAL_GUIDANCE[
                "v22_verification_repeat"
            ],
        ),
        (
            "w3b",
            "v22_post_verify_idle",
            _V22_REASON_CODE_FACTUAL_GUIDANCE["v22_post_verify_idle"],
        ),
    ],
)
def test_w1_mature_v22_semantic_and_nosem_emit_identical_factual_messages(
    monkeypatch, scenario, expected_reason, expected_message
):
    semantic_results, semantic_client, _ = _v22_scenario_results(
        monkeypatch, "W1-MATURE-V22", scenario
    )
    nosem_results, nosem_client, _ = _v22_scenario_results(
        monkeypatch, "W1-MATURE-V22-NOSEM", scenario
    )
    assert semantic_client.calls == 1
    assert nosem_client.calls == 0
    semantic_delivered = _delivered(semantic_results)
    nosem_delivered = _delivered(nosem_results)
    assert len(semantic_delivered) == 1
    assert len(nosem_delivered) == 1
    semantic_decision = semantic_delivered[0]
    nosem_decision = nosem_delivered[0]
    assert semantic_decision.audit.reason_code == expected_reason
    assert nosem_decision.audit.reason_code == expected_reason
    assert semantic_decision.payload is not None
    assert nosem_decision.payload is not None
    assert semantic_decision.payload.message == expected_message
    assert nosem_decision.payload.message == expected_message
    assert (
        semantic_decision.payload.message
        == nosem_decision.payload.message
    )
    assert (
        "Remove this raw wording"
        not in semantic_decision.payload.message
    )


def test_w1_mature_v22_placebo_real_receipts_emit_only_at_batches_10_and_22(
    monkeypatch,
):
    policy = build_stage25_policy("W1-MATURE-V22-PLACEBO")
    assert policy.staged_placebo_mode is True
    assert policy.balance_receipt_count_mode == "host_aware_receipt"
    assert all(
        action is InterventionAction.OBSERVE_ONLY
        for action in policy.subtype_actions.values()
    )
    args = {"file_path": "/repo/src/app.py"}
    calls = []
    call_events = []
    for batch in range(1, 23):
        call_id = f"call-{batch}"
        calls.append(
            PendingCall(
                trace_id=TID,
                call_id=call_id,
                original_call_id=None,
                message_index=batch,
                call_index=0,
                tool_name_raw="Read",
                arguments_raw=json.dumps(args, sort_keys=True),
                arguments=dict(args),
                argument_status="valid",
                source_ref={},
                batch_id=f"b{batch}",
            )
        )
        call_events.append(
            _event(
                f"{call_id}-call",
                batch * 2,
                "tool_call",
                call_id=call_id,
                tool_name_raw="Read",
                arguments=dict(args),
                argument_status="valid",
                cwd="/repo",
            )
        )
    trace = TraceBundle(
        trace_id=TID,
        source="github",
        channel="test",
        dialect="entire-claude",
        cwd="/repo",
        path_platform="posix",
        calls=tuple(calls),
        events=(_prompt("Inspect the repository files."), *call_events),
    )
    session = _session(trace, policy)
    session.on_lifecycle_event(trace.events[0])
    monkeypatch.setattr(
        session,
        "on_post_tool_result",
        lambda event: IncrementalUnitDelta((), (), (), 0.0),
    )
    governor = OnlineGovernor(
        session,
        policy=policy,
        host_capabilities=HOST_CAPABILITIES,
        balance=LightweightBalanceLoop(),
        scope=("dsh", "run", TID, ACTOR, 0),
    )

    placebo_deliveries = {}
    for batch in range(1, 23):
        call = calls[batch - 1]
        attempt_id = f"attempt-{batch}"
        pre_decision = governor.handle_pre_tool_call(
            turn_id="turn-1",
            attempt_id=attempt_id,
            call=call,
            event=call_events[batch - 1],
            tool_name="Read",
            tool_input=dict(args),
            cwd="/repo",
            is_final_deliverable=False,
            path_platform="posix",
        )
        result_event = _event(
            f"call-{batch}-result",
            batch * 2 + 1,
            "tool_result",
            call_id=call.call_id,
            tool_name_raw="Read",
            arguments=dict(args),
            content="ok",
            status="success",
            result_status="complete",
            cwd="/repo",
            source_ref={
                "host": "dsh",
                "is_error": False,
                "exit_code": 0,
                "truncated": False,
            },
            batch_id=f"b{batch}",
        )
        post_decisions = governor.handle_post_tool_result(
            turn_id="turn-1",
            event=result_event,
            call_succeeded=True,
            tool_name="Read",
            tool_input=dict(args),
            cwd="/repo",
            path_platform="posix",
        )
        for decision in (pre_decision, *post_decisions):
            if decision.action is InterventionAction.OBSERVE_ONLY:
                assert decision.payload is None
                continue
            assert decision.action is InterventionAction.REMIND_POST
            assert decision.audit.reason_code == "v22_placebo_checkpoint"
            assert decision.payload is not None
            assert decision.payload.message == _V22_PLACEBO_GUIDANCE
            assert batch not in placebo_deliveries
            placebo_deliveries[batch] = decision
            assert governor.ack(
                decision.payload.delivery_id,
                stage="model_visible",
                evidence_id=f"ev-{batch}",
            ) is True

    assert sorted(placebo_deliveries) == [10, 22]
    first = placebo_deliveries[10]
    second = placebo_deliveries[22]
    assert first.payload is not None
    assert second.payload is not None
    assert first.payload.delivery_id != second.payload.delivery_id
    assert governor._v22_placebo_emitted_batches == {10, 22}
    assert governor._v22_candidate_checks == 0
    assert governor._v22_physical_semantic_requests == 0
    assert governor._v22_proposals_emitted == 0
    assert governor._v22_visible_receipts_confirmed == 0
    assert governor._v2_progress.semantic_calls_used == 0
    assert governor._v2_progress.visible_reminders_delivered == 0
    assert governor._v2_progress.window_checked == set()
    assert not session.semantic_evidence


# -- W1-MATURE-V24: deterministic staged levers, full delivery path ---------


def _v23_codes(results) -> list[str]:
    return [decision.audit.reason_code for decision in _delivered(results)]


def test_w1_mature_v24_followup_waits_for_the_receipt(monkeypatch):
    policy = build_stage25_policy("W1-MATURE-V24")
    assert policy.staged_enable_w1 is False
    client = _F6ClientStub([])
    governor, session = _v2_governor(monkeypatch, policy, client)
    results, index = _read_batches(governor, 0, range(1, 7))
    assert _v23_codes(results) == []
    results, index = _read_batches(governor, index, [7])
    first = _delivered(results)
    assert _v23_codes(results) == ["v23_explore"]
    assert first[0].payload.message == (
        "7 steps in and nothing written yet. Start the change now "
        '("Implement the requested change in src/app.py"): write a first '
        "working version from what is already open, and look up a detail only "
        "when an edit needs it."
    )
    # Sent but not confirmed: the follow-up must not fire yet.
    results, index = _read_batches(governor, index, range(8, 12))
    assert _v23_codes(results) == []
    assert governor.ack(
        first[0].payload.delivery_id,
        stage="model_visible",
        evidence_id="ev-explore",
    ) is True
    assert governor._v2_progress.visible_reminders_delivered == 1
    results, index = _read_batches(governor, index, range(12, 14))
    assert _v23_codes(results) == []
    # Third batch after the receipt, inside the same-subtype cooldown.
    results, index = _read_batches(governor, index, [14])
    assert _v23_codes(results) == ["v23_explore_followup"]
    results, index = _read_batches(governor, index, range(17, 30))
    assert _v23_codes(results) == []
    assert client.calls == 0
    rows = _v2_rows(session, "v2_explore")
    assert [row["outcome"] for row in rows] == ["rule_only_intervene"]
    assert rows[0]["batch_count"] == 7


@pytest.mark.parametrize(
    ("tool_name", "tool_input"),
    [
        ("Write", {"file_path": "/repo/src/app.py", "content": "x"}),
        ("apply_patch", {"input": "*** Begin Patch\n*** Update File: src/app.py\n@@\n-a\n+b\n*** End Patch"}),
        ("pwsh", {"command": "Set-Content -Path src/app.py -Value x"}),
    ],
)
def test_w1_mature_v24_real_edit_silences_explore(
    monkeypatch, tool_name, tool_input
):
    governor, _ = _v2_governor(
        monkeypatch, build_stage25_policy("W1-MATURE-V24"), _F6ClientStub([])
    )
    _, index = _read_batches(governor, 0, range(1, 6))
    _post_result(
        governor,
        index=index + 1,
        batch_id="edit",
        tool_name=tool_name,
        tool_input=tool_input,
    )
    results, _ = _read_batches(governor, index + 1, range(7, 20))
    assert _v23_codes(results) == []


def test_w1_mature_v24_install_is_not_an_edit(monkeypatch):
    governor, _ = _v2_governor(
        monkeypatch, build_stage25_policy("W1-MATURE-V24"), _F6ClientStub([])
    )
    _, index = _read_batches(governor, 0, range(1, 6))
    _post_result(
        governor,
        index=index + 1,
        batch_id="install",
        tool_name="pwsh",
        tool_input={"command": "npm ci"},
    )
    results, _ = _read_batches(governor, index + 1, range(7, 12))
    assert _v23_codes(results) == ["v23_explore"]


def test_w1_mature_v24_page_check_follows_explore_despite_cooldown(
    monkeypatch,
):
    governor, _ = _v2_governor(
        monkeypatch, build_stage25_policy("W1-MATURE-V24"), _F6ClientStub([])
    )
    results, index = _read_batches(governor, 0, range(1, 10))
    assert _v23_codes(results) == ["v23_explore"]
    _, index = _read_batches(governor, index, [10])
    results = [
        _post_result(
            governor,
            index=index + 1,
            batch_id="shot",
            tool_name="pwsh",
            tool_input={
                "command": "chrome --headless --screenshot=a.png file:///a.html"
            },
        )
    ]
    assert _v23_codes(results) == ["v23_page_check_plan"]


# -- W1-MATURE-V24: finish check, full delivery path ------------------------


class _FinishClientStub:
    """Answers the delivery check with fixed model text."""

    def __init__(self, raw: str = "", error: Exception | None = None) -> None:
        self._raw, self._error = raw, error
        self.prompts: list[str] = []

    def verify_json(self, prompt: str, parse, *, reasoning: bool):
        assert reasoning is False
        self.prompts.append(prompt)
        if self._error is not None:
            raise self._error
        return parse(self._raw)


_FINISH_MET = (
    '{"items": [{"need": "change src/app.py", "status": "met", '
    '"evidence": "src/app.py, pytest"}]}'
)


def _finish_session(monkeypatch, client):
    governor, session = _v2_governor(
        monkeypatch, build_stage25_policy("W1-MATURE-V24"), client
    )
    results = [
        _post_result(
            governor,
            index=1,
            batch_id="b1",
            tool_name="Write",
            tool_input={"file_path": "/repo/src/app.py", "content": "x"},
        )
    ]
    for index, command in ((2, "pytest -q"), (3, "ruff check src")):
        results.append(
            _post_result(
                governor,
                index=index,
                batch_id="b2",
                tool_name="pwsh",
                tool_input={"command": command},
            )
        )
    results.append(_post_result(governor, index=4, batch_id="b3"))
    return governor, session, results


def test_w1_mature_v24_finish_note_is_sent_once(monkeypatch):
    client = _FinishClientStub(_FINISH_MET)
    governor, session, results = _finish_session(monkeypatch, client)
    assert _v23_codes(results) == ["v23_finish"]
    assert _delivered(results)[0].payload.message == (
        "Everything requested is in place: change src/app.py. Passed since the "
        "last edit: pytest -q. The work is ready for the final answer."
    )
    assert len(client.prompts) == 1
    assert "Implement the requested change in src/app.py." in client.prompts[0]
    assert [r["outcome"] for r in _v2_rows(session, "v2_finish_check")] == [
        "delivered"
    ]
    assert governor.ack(
        _delivered(results)[0].payload.delivery_id,
        stage="model_visible",
        evidence_id="ev-finish",
    )
    later, _ = _read_batches(governor, 4, range(4, 20))
    assert _v23_codes(later) == []
    assert len(client.prompts) == 1


@pytest.mark.parametrize(
    ("client", "outcome"),
    [
        (_FinishClientStub(_FINISH_MET.replace('"met"', '"missing"')), "incomplete"),
        (_FinishClientStub("not json"), "error"),
        (_FinishClientStub(error=RuntimeError("down")), "error"),
        (None, "unavailable"),
    ],
)
def test_w1_mature_v24_finish_stays_silent_without_a_clean_answer(
    monkeypatch, client, outcome
):
    _, session, results = _finish_session(monkeypatch, client)
    assert _v23_codes(results) == []
    assert [r["outcome"] for r in _v2_rows(session, "v2_finish_check")] == [
        outcome
    ]


# -- W1-MATURE-V25: ask whether the user wants a change ---------------------


@pytest.mark.parametrize(
    ("client", "codes", "outcome"),
    [
        (_FinishClientStub('{"kind": "change"}'), ["v23_explore"], "change"),
        (_FinishClientStub('{"kind": "answer"}'), ["v23_explore_answer"], "answer"),
        (_FinishClientStub("not json"), [], "error"),
        (_FinishClientStub(error=RuntimeError("down")), [], "error"),
        (None, [], "unavailable"),
    ],
)
def test_w1_mature_v25_asks_before_urging_a_change(
    monkeypatch, client, codes, outcome
):
    governor, session = _v2_governor(
        monkeypatch, build_stage25_policy("W1-MATURE-V25"), client
    )
    results, _ = _read_batches(governor, 0, range(1, 12))
    assert _v23_codes(results) == codes
    assert [r["outcome"] for r in _v2_rows(session, "v2_request_kind")] == [
        outcome
    ]
    if client is not None:
        assert len(client.prompts) == 1
        assert "Implement the requested change in src/app.py." in client.prompts[0]
