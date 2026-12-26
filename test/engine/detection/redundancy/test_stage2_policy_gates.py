"""Stage 2 tests for structure-preserving pre-intent gating, scoped intent cache,
atomic run-level budget, and semantic_evidence.jsonl persistence."""

from __future__ import annotations

import json
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from src.engine.detection.redundancy.intent import IntentChecklist
from src.engine.detection.redundancy.judge import RedundancyVerdict
from src.engine.detection.redundancy.online_engine import OnlineDetectionSession
from src.engine.detection.redundancy.online_policy import (
    AblationArm,
    OnlinePolicyConfig,
    RetryReleaseRule,
)
from src.engine.detection.redundancy.online_runtime import (
    POLICY_REVISION,
    RunIntentBudget,
    SemanticRuntime,
    build_governor,
    stage2_policy_for_arm,
)
from src.engine.agent_adapters.offline import offline_graph_context
from src.engine.modeling.metrics.rq4_accounting import TrajectoryLedger
from src.engine.evaluation.trace import PendingCall, ReplayEvent, TraceBundle


def _call(
    call_id: str,
    tool: str,
    arguments: dict[str, Any],
    *,
    message_index: int = 0,
    call_index: int = 0,
) -> PendingCall:
    return PendingCall(
        trace_id="sess-s2",
        call_id=call_id,
        original_call_id=None,
        tool_name_raw=tool,
        arguments_raw=json.dumps(arguments, sort_keys=True),
        arguments=dict(arguments),
        argument_status="valid",
        message_index=message_index,
        call_index=call_index,
        batch_id=None,
    )


def _event(
    event_id: str,
    seq: int,
    kind: str,
    *,
    role: str | None = None,
    origin: str | None = None,
    content: str | None = None,
    call_id: str | None = None,
    tool_name_raw: str | None = None,
    arguments: dict[str, Any] | None = None,
    status: str | None = None,
    result_status: str | None = None,
    cwd: str | None = "/repo",
    source_ref: dict[str, Any] | None = None,
) -> ReplayEvent:
    return ReplayEvent(
        event_id=event_id,
        trace_id="sess-s2",
        order_key=(seq, 0),
        kind=kind,
        role=role,
        origin=origin,
        content=content,
        visible_text=content,
        call_id=call_id,
        tool_name_raw=tool_name_raw,
        arguments_raw=(
            json.dumps(arguments, sort_keys=True) if arguments is not None else None
        ),
        arguments=dict(arguments) if arguments is not None else None,
        argument_status="valid" if arguments is not None else "missing",
        status=status,
        result_status=result_status,
        cwd=cwd,
        source_ref=dict(source_ref or {}),
    )


class _SpyIntentProvider:
    """Deterministic intent provider recording every physical call."""

    is_available = True
    _model = "deepseek-chat"

    def __init__(
        self,
        *,
        checklist_error: str | None = None,
        raise_exc: Exception | None = None,
    ) -> None:
        self.checklist_error = checklist_error
        self.raise_exc = raise_exc
        self.calls: list[tuple[str, Any]] = []
        self._emit = None
        self._next_id = None

    def bind_attempt_sink(self, emit, next_id, deadline=None):
        self._emit = emit
        self._next_id = next_id

    def _emit_pair(self, status: str = "ok") -> None:
        if self._emit is None or self._next_id is None:
            return
        aid = self._next_id()
        self._emit(
            {
                "attempt_id": aid,
                "role": "provider",
                "model_id": self._model,
                "revision": 0,
                "lifecycle": "pending",
                "status": "unknown",
                "usage": {},
            }
        )
        self._emit(
            {
                "attempt_id": aid,
                "role": "provider",
                "model_id": self._model,
                "revision": 1,
                "lifecycle": "terminal",
                "status": status,
                "usage": {"prompt_tokens": 10, "completion_tokens": 5},
            }
        )

    def derive_intent_checklists(self, prefixes, *args, **kwargs):
        self.calls.append(("derive_intent_checklists", prefixes))
        if self.raise_exc is not None:
            raise self.raise_exc
        self._emit_pair(status="error" if self.checklist_error else "ok")
        if self.checklist_error:
            return SimpleNamespace(
                content=None,
                error_kind=self.checklist_error,
                http_status=500,
                initial_request_count=1,
                format_retry_count=0,
                format_retry_recovered=0,
            )
        results = [
            {
                "intent_prefix_id": item["intent_prefix_id"],
                "checklist": ["inspect repo"],
                "open_authorization": False,
                "constraints": [],
            }
            for item in prefixes
        ]
        return SimpleNamespace(
            content=json.dumps({"results": results}),
            error_kind=None,
            http_status=200,
            initial_request_count=1,
            format_retry_count=0,
            format_retry_recovered=0,
        )

    def map_actions_to_checklist(self, cases, *args, **kwargs):
        self.calls.append(("map_actions_to_checklist", cases))
        self._emit_pair()
        results = [
            {
                "candidate_id": case["candidate_id"],
                "mapped": True,
                "rationale": "aligned",
            }
            for case in cases
        ]
        return SimpleNamespace(
            content=json.dumps({"results": results}),
            error_kind=None,
            http_status=200,
            initial_request_count=1,
            format_retry_count=0,
            format_retry_recovered=0,
        )


def _runtime(provider: Any, emitted: list[dict] | None = None, deadline=None) -> SemanticRuntime:
    return SemanticRuntime(
        intent_provider=provider,
        f6_client=None,
        intent_model="deepseek-chat",
        f6_model="deepseek-flash",
        revision=POLICY_REVISION,
        deadline=deadline or (lambda: time.monotonic() + 60.0),
        emit=(emitted.append if emitted is not None else (lambda _row: None)),
        next_id=lambda: "req",
        test_only=True,
    )


def _structural_repeat_trace() -> tuple[
    TraceBundle,
    dict[str, PendingCall],
    dict[str, ReplayEvent],
]:
    """Trace with repeated Read (A.1) and repeated Write/Edit (B.1) and repeated search (C.2)."""

    read_args = {"file_path": "/repo/a.py"}
    grep_args = {"pattern": "hello", "path": "/repo"}
    write_args = {"file_path": "/repo/b.py", "content": "same\n"}

    calls = {
        "r1": _call("r1", "Read", read_args, message_index=0, call_index=0),
        "r2": _call("r2", "Read", read_args, message_index=1, call_index=0),
        "g1": _call("g1", "Grep", grep_args, message_index=2, call_index=0),
        "g2": _call("g2", "Grep", grep_args, message_index=3, call_index=0),
        "w1": _call("w1", "Write", write_args, message_index=4, call_index=0),
        "w2": _call("w2", "Write", write_args, message_index=5, call_index=0),
    }
    events = {
        "prompt": _event(
            "prompt", 0, "message", role="user", origin="human", content="Inspect /repo/a.py"
        ),
        "r1-call": _event(
            "r1-call", 1, "tool_call", call_id="r1", tool_name_raw="Read", arguments=read_args
        ),
        "r1-res": _event(
            "r1-res", 2, "tool_result", call_id="r1", status="success", result_status="complete", content="line\n" * 10
        ),
        "r2-call": _event(
            "r2-call", 3, "tool_call", call_id="r2", tool_name_raw="Read", arguments=read_args
        ),
        "r2-res": _event(
            "r2-res", 4, "tool_result", call_id="r2", status="success", result_status="complete", content="line\n" * 10
        ),
        "g1-call": _event(
            "g1-call", 5, "tool_call", call_id="g1", tool_name_raw="Grep", arguments=grep_args
        ),
        "g1-res": _event(
            "g1-res", 6, "tool_result", call_id="g1", status="success", result_status="complete", content="a.py:1:hello"
        ),
        "g2-call": _event(
            "g2-call", 7, "tool_call", call_id="g2", tool_name_raw="Grep", arguments=grep_args
        ),
        "g2-res": _event(
            "g2-res", 8, "tool_result", call_id="g2", status="success", result_status="complete", content="a.py:1:hello"
        ),
        "w1-call": _event(
            "w1-call", 9, "tool_call", call_id="w1", tool_name_raw="Write", arguments=write_args
        ),
        "w1-res": _event(
            "w1-res", 10, "tool_result", call_id="w1", status="success", result_status="complete", content="ok"
        ),
        "w2-call": _event(
            "w2-call", 11, "tool_call", call_id="w2", tool_name_raw="Write", arguments=write_args
        ),
        "w2-res": _event(
            "w2-res", 12, "tool_result", call_id="w2", status="success", result_status="complete", content="ok"
        ),
    }
    trace = TraceBundle(
        trace_id="sess-s2",
        source="github",
        channel="test",
        dialect="entire-claude",
        cwd="/repo",
        path_platform="posix",
        calls=tuple(calls.values()),
        events=tuple(events.values()),
    )
    return trace, calls, events


def _run_structural_replay(
    tmp_path: Path,
    *,
    max_calls: int,
    gate_mode: str,
    expired: bool = False,
) -> tuple[dict[str, str | None], dict[str, str], list[dict[str, Any]], int]:
    trace, calls, events = _structural_repeat_trace()
    provider = _SpyIntentProvider()
    emitted: list[dict] = []
    ev_path = tmp_path / f"semantic_evidence_{max_calls}_{gate_mode}_{expired}.jsonl"
    policy = stage2_policy_for_arm(
        AblationArm.FULL,
        pre_intent_gate_mode=gate_mode,  # type: ignore[arg-type]
        max_intent_llm_calls_per_run=max_calls,
    )
    gov = build_governor(
        scope=("codex", f"run-{max_calls}-{gate_mode}", "sess-s2", "main", 0),
        arm=AblationArm.FULL,
        context=offline_graph_context(trace),
        capabilities=frozenset({"pre_tool_deny", "prompt_context"}),
        semantic=_runtime(
            provider,
            emitted=emitted,
            deadline=(lambda: 0.0) if expired else (lambda: time.monotonic() + 60.0),
        ),
        ledger=TrajectoryLedger(task_id="t", harness="codex", model_id="m"),
        audit_path=tmp_path / f"audit_{max_calls}_{gate_mode}_{expired}.jsonl",
        policy_config=policy,
        semantic_evidence_path=ev_path,
    )
    session = gov._session
    session.on_lifecycle_event(events["prompt"])

    pre_hits: dict[str, str | None] = {}
    for cid in ("r1", "r2", "g1", "g2", "w1", "w2"):
        step = session.predict_pre_tool(calls[cid], events[f"{cid}-call"])
        pre_hits[cid] = (
            step.hit.subtype.policy_subtype
            if step.hit is not None and step.hit.decided_by in {"rule1", "structural"}
            else None
        )
        session.commit_tool_call(calls[cid], events[f"{cid}-call"])
        session.on_post_tool_result(events[f"{cid}-res"])

    fin = session.finalize()
    final_structural = {
        unit: hit.subtype.policy_subtype
        for unit, hit in fin.final_hits_by_unit.items()
        if hit.decided_by in {"rule1", "structural"}
    }
    ev_rows = (
        [
            json.loads(ln)
            for ln in ev_path.read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        if ev_path.exists()
        else []
    )
    return pre_hits, final_structural, ev_rows, len(provider.calls)


def test_p0_08_structural_hits_are_100_percent_identical_between_budget_999_and_0(
    tmp_path: Path,
) -> None:
    """P0-08: skipping semantic calls (gate, budget=0, or expired deadline) must NEVER drop structural hits."""

    pre_999, final_999, _, calls_999 = _run_structural_replay(
        tmp_path, max_calls=999, gate_mode="always"
    )
    pre_0, final_0, ev_0, calls_0 = _run_structural_replay(
        tmp_path, max_calls=0, gate_mode="always"
    )
    pre_gated, final_gated, ev_gated, _ = _run_structural_replay(
        tmp_path, max_calls=999, gate_mode="first_or_mutating"
    )
    pre_expired, final_expired, ev_expired, calls_exp = _run_structural_replay(
        tmp_path, max_calls=999, gate_mode="always", expired=True
    )

    assert pre_999["r2"] == "A.1"
    assert pre_0 == pre_999
    assert final_0 == final_999
    assert pre_gated == pre_999
    assert final_gated == final_999
    assert pre_expired == pre_999
    assert final_expired == final_999
    assert calls_0 == 0
    assert calls_exp == 0
    assert calls_999 >= 0
    assert any(r["outcome"] == "budget_exhausted" for r in ev_0)
    assert any(r["outcome"] == "policy_skipped" for r in ev_gated)
    assert any(r["outcome"] == "timeout" for r in ev_expired)


def test_p0_10_scoped_intent_cache_key_isolation_and_no_poisoning_on_failure(
    tmp_path: Path,
) -> None:
    """P0-10: cache key binds (run_id, session_id, actor, prompt_generation, prefix_sha256);
    new actor / user follow-up re-earns first-call eligibility; errors never populate success cache."""

    write_args = {"file_path": "/repo/x.py", "content": "x = 1\n"}
    read_args = {"file_path": "/repo/a.py"}
    calls = {
        "r1": _call("r1", "Read", read_args, message_index=0),
        "r2": _call("r2", "Read", read_args, message_index=1),
        "w1": _call("w1", "Write", write_args, message_index=2),
        "r3": _call("r3", "Read", read_args, message_index=3),
    }
    events = {
        "p1": _event("p1", 0, "message", role="user", origin="human", content="First task"),
        "r1-call": _event("r1-call", 1, "tool_call", call_id="r1", tool_name_raw="Read", arguments=read_args),
        "r2-call": _event("r2-call", 2, "tool_call", call_id="r2", tool_name_raw="Read", arguments=read_args),
        "w1-call": _event("w1-call", 3, "tool_call", call_id="w1", tool_name_raw="Write", arguments=write_args),
        "p2": _event("p2", 4, "message", role="user", origin="human", content="Follow-up: now edit x.py"),
        "r3-call": _event("r3-call", 5, "tool_call", call_id="r3", tool_name_raw="Read", arguments=read_args),
    }
    trace = TraceBundle(
        trace_id="sess-s2",
        source="github",
        channel="test",
        dialect="entire-claude",
        cwd="/repo",
        path_platform="posix",
        calls=tuple(calls.values()),
        events=tuple(events.values()),
    )

    # 1. Transient error must NOT write into success cache.
    failing_provider = _SpyIntentProvider(checklist_error="server_error")
    ev_path = tmp_path / "sem_ev_fail.jsonl"
    gov = build_governor(
        scope=("codex", "run-cache", "sess-s2", "main", 0),
        arm=AblationArm.FULL,
        context=offline_graph_context(trace),
        capabilities=frozenset({"pre_tool_deny", "prompt_context"}),
        semantic=_runtime(failing_provider),
        ledger=TrajectoryLedger(task_id="t", harness="codex", model_id="m"),
        audit_path=tmp_path / "audit-fail.jsonl",
        policy_config=stage2_policy_for_arm(AblationArm.FULL, pre_intent_gate_mode="always"),
        semantic_evidence_path=ev_path,
    )
    sess = gov._session
    sess.on_lifecycle_event(events["p1"])
    key_gen1 = sess._current_intent_cache_key()
    assert key_gen1[:4] == ("run-cache", "sess-s2", "main", 1)
    assert len(key_gen1[4]) == 64

    sess.predict_pre_tool(calls["w1"], events["w1-call"])
    assert key_gen1 not in sess._scoped_intent_cache
    assert sess._detector.failed_checklists == {}
    ev_rows = [json.loads(ln) for ln in ev_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert any(r["outcome"] == "error" for r in ev_rows)

    # 2. Recovering provider succeeds -> populates scoped cache; follow-up prompt changes key
    #    and re-earns first-call eligibility under first_or_mutating.
    ok_provider = _SpyIntentProvider()
    ev_path_ok = tmp_path / "sem_ev_ok.jsonl"
    gov_ok = build_governor(
        scope=("codex", "run-cache-2", "sess-s2", "main", 0),
        arm=AblationArm.FULL,
        context=offline_graph_context(trace),
        capabilities=frozenset({"pre_tool_deny", "prompt_context"}),
        semantic=_runtime(ok_provider),
        ledger=TrajectoryLedger(task_id="t", harness="codex", model_id="m"),
        audit_path=tmp_path / "audit-ok.jsonl",
        policy_config=stage2_policy_for_arm(AblationArm.FULL, pre_intent_gate_mode="first_or_mutating"),
        semantic_evidence_path=ev_path_ok,
    )
    sess_ok = gov_ok._session
    sess_ok.on_lifecycle_event(events["p1"])
    k1 = sess_ok._current_intent_cache_key()
    # First read call consumes first-call slot; second read call is policy_skipped.
    sess_ok.predict_pre_tool(calls["r1"], events["r1-call"])
    sess_ok.predict_pre_tool(calls["r2"], events["r2-call"])
    # Mutating write runs semantic & populates cache for k1.
    sess_ok.predict_pre_tool(calls["w1"], events["w1-call"])
    assert k1 in sess_ok._scoped_intent_cache
    derive_count_after_first = sum(
        1 for name, _ in ok_provider.calls if name == "derive_intent_checklists"
    )
    assert derive_count_after_first == 1

    # Second write in same prompt generation reuses scoped checklist cache (no second derive!).
    sess_ok.predict_pre_tool(calls["w1"], events["w1-call"])
    derive_count_after_second = sum(
        1 for name, _ in ok_provider.calls if name == "derive_intent_checklists"
    )
    assert derive_count_after_second == 1

    # Follow-up user prompt advances prompt_generation, changes prefix sha256,
    # and re-grants first-call eligibility (so r3 is NOT policy_skipped!).
    sess_ok.on_lifecycle_event(events["p2"])
    k2 = sess_ok._current_intent_cache_key()
    assert k2 != k1
    assert k2[3] == 2
    assert k2[4] != k1[4]

    ev_before_r3 = len(sess_ok.semantic_evidence)
    sess_ok.predict_pre_tool(calls["r3"], events["r3-call"])
    r3_rows = sess_ok.semantic_evidence[ev_before_r3:]
    assert not any(
        r["reason"] == "pre_intent_gate_first_or_mutating" for r in r3_rows
    )

    # Distinct subagent actor produces a distinct scoped cache key.
    sub_gov = build_governor(
        scope=("codex", "run-cache-2", "sess-s2", "subagent-a", 0),
        arm=AblationArm.FULL,
        context=offline_graph_context(trace),
        capabilities=frozenset({"pre_tool_deny", "prompt_context"}),
        semantic=_runtime(ok_provider),
        ledger=TrajectoryLedger(task_id="t", harness="codex", model_id="m"),
        audit_path=tmp_path / "audit-sub.jsonl",
        policy_config=stage2_policy_for_arm(AblationArm.FULL, pre_intent_gate_mode="first_or_mutating"),
    )
    sub_gov._session.on_lifecycle_event(events["p1"])
    k_sub = sub_gov._session._current_intent_cache_key()
    assert k_sub[2] == "subagent-a"
    assert k_sub != k1
