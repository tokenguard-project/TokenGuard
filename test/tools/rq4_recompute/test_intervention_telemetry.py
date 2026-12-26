"""C7 read-only offline intervention telemetry tests (synthetic, no API/data)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
MODULE_PATH = ROOT / "tools" / "rq4-recompute" / "intervention_telemetry.py"


def _load():
    spec = importlib.util.spec_from_file_location(
        "rq4_intervention_telemetry", MODULE_PATH
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["rq4_intervention_telemetry"] = mod
    spec.loader.exec_module(mod)
    return mod


def _decision(
    did: str | None,
    *,
    sid: str,
    turn: str = "turn1",
    call_id: str | None = "call1",
    action: str | None = "block_pre",
    subtype: str | None = "A.1",
    decided_at: float = 1.0,
    allow_execution: bool = False,
    balance_decision: str | None = None,
    reason_code: str | None = None,
    stage: str = "pre",
    non_execution_proven: bool | None = None,
    actor: str | None = None,
    target_key: str | None = None,
    trigger_step_seq: int | None = None,
    turn_ordinal: int | None = None,
) -> dict[str, Any]:
    return {
        "delivery_id": did,
        "session_id": sid,
        "actor": actor,
        "target_key": target_key,
        "trigger_step_seq": trigger_step_seq,
        "turn_ordinal": turn_ordinal,
        "non_execution_proven": non_execution_proven,
        "turn_id": turn,
        "call_id": call_id,
        "attempt_id": call_id,
        "stage": stage,
        "detected": True,
        "policy_subtype": subtype,
        "raw_subtype": subtype,
        "policy_action": action,
        "balance_decision": balance_decision,
        "allow_execution": allow_execution,
        "decided_at": decided_at,
        "written_at": None,
        "host_applied_at": None,
        "model_visible_at": None,
        "confirmed_at": None,
        "is_false_positive": None,
        "evidence_id": None,
        "receipt_stage": None,
        "supersedes": None,
        "reason_code": reason_code,
    }


def _receipt_rows(
    base: dict[str, Any],
    *,
    written: float = 2.0,
    host_applied: float = 2.1,
    model_visible: float = 2.2,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    seen: dict[str, float] = {}
    for stage, at in (
        ("written", written),
        ("host_applied", host_applied),
        ("model_visible", model_visible),
    ):
        seen[f"{stage}_at"] = at
        row = dict(base)
        row.update(seen)
        row["receipt_stage"] = stage
        row["reason_code"] = "receipt"
        row["supersedes"] = base["delivery_id"]
        rows.append(row)
    return rows


def _confirmed(
    did: str,
    *,
    sid: str,
    turn: str = "turn1",
    call_id: str | None = "call1",
    action: str = "block_pre",
    subtype: str = "A.1",
    decided_at: float = 1.0,
    allow_execution: bool = False,
    written: float | None = None,
    host_applied: float | None = None,
    model_visible: float | None = None,
    reason_code: str | None = None,
    non_execution_proven: bool | None = True,
    balance_decision: str | None = None,
    actor: str | None = None,
    target_key: str | None = None,
    trigger_step_seq: int | None = None,
    turn_ordinal: int | None = None,
) -> list[dict[str, Any]]:
    base = _decision(
        did,
        sid=sid,
        turn=turn,
        call_id=call_id,
        action=action,
        subtype=subtype,
        decided_at=decided_at,
        allow_execution=allow_execution,
        balance_decision=balance_decision,
        reason_code=reason_code,
        non_execution_proven=non_execution_proven,
        actor=actor,
        target_key=target_key,
        trigger_step_seq=trigger_step_seq,
        turn_ordinal=turn_ordinal,
    )
    w = decided_at + 0.1 if written is None else written
    h = decided_at + 0.2 if host_applied is None else host_applied
    v = decided_at + 0.3 if model_visible is None else model_visible
    return [base, *_receipt_rows(base, written=w, host_applied=h, model_visible=v)]


def _legacy_row(base: dict[str, Any], *, stage: str = "written", at: float = 2.0):
    row = dict(base)
    row[f"{stage}_at"] = at
    row["receipt_stage"] = stage
    row["reason_code"] = "legacy_unverified"
    row["supersedes"] = base["delivery_id"]
    return row


def _correction_row(base: dict[str, Any], *, at: float = 2.3):
    row = dict(base)
    row["receipt_stage"] = "correction"
    row["reason_code"] = "execution_contradicted"
    row["evidence_id"] = "ev-corr"
    row["supersedes"] = base["delivery_id"]
    return row


def _step(
    sid: str,
    call_id: str,
    seq: int,
    target: str | None,
    *,
    actor: str = "main",
    ts: float | None = None,
    task_id: str | None = None,
) -> dict[str, Any]:
    return {
        "session_id": sid,
        "actor": actor,
        "call_id": call_id,
        "seq": seq,
        "target": target,
        "ts": float(seq) if ts is None else ts,
        "task_id": task_id if task_id is not None else sid,
        "executed": True,
    }


def _window_steps(sid: str, targets: list[str | None], *, task_id: str | None = None):
    return [
        _step(sid, f"c{i + 1}", i + 1, target, task_id=task_id)
        for i, target in enumerate(targets)
    ]


def test_retry_bypass_rate_buckets_do_not_treat_missing_as_zero() -> None:
    mod = _load()
    rows: list[Any] = []
    steps: list[Any] = []

    # d1: confirmed + same-target retry inside the next 3 real steps -> bypass.
    rows += _confirmed("d1", sid="s-d1", call_id="c1")
    steps += _window_steps("s-d1", ["file:a.py", "file:b.py", "file:a.py", "file:c.py"])

    # d2: confirmed + no same-target retry -> eligible, no bypass.
    rows += _confirmed("d2", sid="s-d2", call_id="c1")
    steps += _window_steps("s-d2", ["file:a.py", "file:b.py", "file:c.py", "file:d.py"])

    # d3: only written+host_applied receipts (no model_visible) -> unconfirmed.
    d3 = _decision("d3", sid="s-d3", call_id="c1")
    d3r = _receipt_rows(
        d3, written=1.1, host_applied=1.2, model_visible=1.3
    )
    rows += [d3, d3r[0], d3r[1]]
    steps += _window_steps("s-d3", ["file:a.py", "file:a.py", "file:a.py", "file:a.py"])

    # d4: confirmed but only 2 subsequent real steps -> window_insufficient.
    rows += _confirmed("d4", sid="s-d4", call_id="c1")
    steps += _window_steps("s-d4", ["file:a.py", "file:b.py", "file:c.py"])

    # d5: confirmed but anchor call never appears in steps -> missing_fields.
    rows += _confirmed("d5", sid="s-d5", call_id="missing")
    steps += [
        _step("s-d5", "c2", 2, "file:b.py"),
        _step("s-d5", "c3", 3, "file:c.py"),
        _step("s-d5", "c4", 4, "file:d.py"),
    ]

    # d6: confirmed but one window step lacks target -> missing_fields.
    rows += _confirmed("d6", sid="s-d6", call_id="c1")
    steps += _window_steps("s-d6", ["file:a.py", "file:b.py", None, "file:c.py"])

    # d7: legacy mark_written only (reason_code=legacy_unverified) -> unconfirmed.
    d7 = _decision("d7", sid="s-d7", call_id="c1")
    rows += [d7, _legacy_row(d7)]
    steps += _window_steps("s-d7", ["file:a.py", "file:a.py", "file:a.py", "file:a.py"])

    # d8: confirmed receipts followed by correction -> contradicted.
    d8_rows = _confirmed("d8", sid="s-d8", call_id="c1")
    rows += [*d8_rows, _correction_row(d8_rows[0])]
    steps += _window_steps("s-d8", ["file:a.py", "file:a.py", "file:a.py", "file:a.py"])

    # d9: confirmed receipts + later legacy snapshot must stay confirmed.
    d9_rows = _confirmed("d9", sid="s-d9", call_id="c1")
    rows += [*d9_rows, _legacy_row(d9_rows[0], at=2.5)]
    steps += _window_steps("s-d9", ["file:a.py", "file:b.py", "file:c.py", "file:d.py"])

    report = mod.compute_intervention_telemetry(rows, steps)
    metric = report.retry_bypass
    assert metric.denominator == 3
    assert metric.numerator == 1
    assert metric.rate == 1 / 3
    den = metric.denominators
    assert den["eligible"] == 3
    assert den["unconfirmed"] == 2
    assert den["window_insufficient"] == 1
    assert den["missing_fields"] == 2
    assert den["contradicted"] == 1
    assert den["technical_error"] == 0
    assert den["non_intervention"] == 0


def test_loop_break_rate_after_confirmed_guidance_reminder() -> None:
    mod = _load()
    rows: list[Any] = []
    steps: list[Any] = []

    # g1: remind_post confirmed; next 3 steps change target -> loop broken.
    rows += _confirmed(
        "g1", sid="s-g1", call_id="c1", action="remind_post", subtype="F.1",
        allow_execution=True,
    )
    steps += _window_steps("s-g1", ["file:a.py", "file:b.py", "file:c.py", "file:d.py"])

    # g2: guide_post confirmed; same target repeats inside window -> not broken.
    rows += _confirmed(
        "g2", sid="s-g2", call_id="c1", action="guide_post", subtype="F.2",
        allow_execution=True,
    )
    steps += _window_steps("s-g2", ["file:a.py", "file:b.py", "file:a.py", "file:c.py"])

    # g3: only 1 subsequent step -> window_insufficient.
    rows += _confirmed(
        "g3", sid="s-g3", call_id="c1", action="remind_post", subtype="F.1",
        allow_execution=True,
    )
    steps += _window_steps("s-g3", ["file:a.py", "file:b.py"])

    # g4: anchor step lacks target -> missing_fields.
    rows += _confirmed(
        "g4", sid="s-g4", call_id="c1", action="guide_post", subtype="F.1",
        allow_execution=True,
    )
    steps += _window_steps("s-g4", [None, "file:b.py", "file:c.py", "file:d.py"])

    # g5: duplicate seq inside the actor stream -> technical_error.
    rows += _confirmed(
        "g5", sid="s-g5", call_id="c1", action="remind_post", subtype="F.1",
        allow_execution=True,
    )
    steps += [
        _step("s-g5", "c1", 1, "file:a.py"),
        _step("s-g5", "c2", 1, "file:b.py"),
        _step("s-g5", "c3", 2, "file:c.py"),
    ]

    report = mod.compute_intervention_telemetry(rows, steps)
    metric = report.loop_break
    assert metric.denominator == 2
    assert metric.numerator == 1
    assert metric.rate == 0.5
    den = metric.denominators
    assert den["eligible"] == 2
    assert den["window_insufficient"] == 1
    assert den["missing_fields"] == 1
    assert den["technical_error"] == 1
    assert den["unconfirmed"] == 0


def test_unconfirmed_only_gives_none_rate_and_unknown_rows_are_errors() -> None:
    mod = _load()
    rows: list[Any] = [
        _decision("u1", sid="s-u1", call_id="c1", action="remind_post", subtype="F.1",
                  allow_execution=True),
        *_confirmed("x1", sid="s-x1", call_id="c1", action="mystery_action",
                    subtype="F.1", allow_execution=True),
        "not-a-mapping-row",
    ]
    steps = _window_steps("s-u1", ["file:a.py", "file:a.py", "file:a.py", "file:a.py"])
    report = mod.compute_intervention_telemetry(rows, steps)
    assert report.loop_break.denominator == 0
    assert report.loop_break.rate is None
    assert report.loop_break.denominators["unconfirmed"] == 1
    assert report.loop_break.denominators["technical_error"] == 1
    assert report.retry_bypass.denominators["technical_error"] == 1
    assert report.errors


def test_affected_tasks_and_posthoc_p2f_timeout_intersections_are_separate() -> None:
    mod = _load()
    rows: list[Any] = []
    steps: list[Any] = []
    rows += _confirmed("t1d", sid="s-t1", call_id="c1", subtype="A.1")
    steps += _window_steps(
        "s-t1", ["file:a.py", "file:b.py", "file:a.py", "file:c.py"], task_id="T1"
    )
    rows += _confirmed("t2d", sid="s-t2", call_id="c1", subtype="A.1")
    steps += _window_steps(
        "s-t2", ["file:a.py", "file:b.py", "file:c.py", "file:d.py"], task_id="T2"
    )

    base = mod.compute_intervention_telemetry(rows, steps)
    assert base.retry_bypass.rate == 0.5
    outcomes = {
        "T1": {"p2f": True, "timeout": False},
        "T2": {"p2f": "yes", "timeout": True},
    }
    report = mod.compute_intervention_telemetry(
        rows, steps, task_outcomes=outcomes
    )
    # Primary rate must not be changed by post-hoc outcomes.
    assert report.retry_bypass.rate == 0.5
    assert report.retry_bypass.denominator == 2
    tasks = {t.task_id: t for t in report.affected_tasks}
    assert set(tasks) == {"T1", "T2"}
    assert tasks["T1"].bypass_count == 1
    assert tasks["T2"].no_bypass_count == 1
    post = report.posthoc_intersections
    assert post.counts["affected_tasks"] == 2
    assert post.counts["p2f"] == 1
    assert post.counts["timeout"] == 1
    assert post.counts["p2f_and_timeout"] == 0
    assert post.counts["invalid_outcomes"] >= 1
    assert post.p2f_task_ids == ("T1",)
    assert post.timeout_task_ids == ("T2",)
    # Invalid "yes" must not be coerced into a p2f hit or False.
    assert "T2" not in post.p2f_task_ids


def test_v3_shadow_circuit_breaker_is_causal_and_keeps_hard_guardrails() -> None:
    mod = _load()
    steps = [
        _step("s1", f"c{i}", i, "file:a.py", ts=float(i * 10), task_id="T1")
        for i in range(1, 7)
    ]
    rows: list[Any] = []
    rows += _confirmed(
        "d1", sid="s1", call_id="c1", action="block_pre", subtype="E.1",
        decided_at=9.5, written=11.0, host_applied=12.0, model_visible=13.0,
    )
    rows += _confirmed(
        "d2", sid="s1", call_id="c2", action="block_pre", subtype="E.1",
        decided_at=19.5, written=21.0, host_applied=22.0, model_visible=23.0,
    )
    rows.append(
        _decision("d0", sid="s1", call_id="c-early", action="block_pre",
                  subtype="E.1", decided_at=15.0)
    )
    rows.append(
        _decision("d3", sid="s1", call_id="c9", action="block_pre",
                  subtype="E.1", decided_at=55.0)
    )

    limits_a = {"s1": {"started_at": 0.0, "budget_seconds": 10000.0,
                       "final_duration_seconds": 1.0}}
    limits_b = {"s1": {"started_at": 0.0, "budget_seconds": 10000.0,
                       "final_duration_seconds": 999999.0}}
    base = mod.compute_intervention_telemetry(
        rows, steps, session_limits=limits_a
    )
    by_id = {d.delivery_id: d for d in base.shadow.decisions}
    assert by_id["d0"].breaker_triggered is False
    assert by_id["d0"].subtype_persisted_before == 0
    assert by_id["d0"].shadow_action == "block_pre"
    assert by_id["d3"].breaker_triggered is True
    assert by_id["d3"].subtype_persisted_before == 2
    assert by_id["d3"].shadow_action == "observe_only"

    # Future rows/steps and final_duration_seconds must not alter past shadow decisions.
    future_rows = list(rows)
    future_rows += _confirmed(
        "d4", sid="s1", call_id="c6", action="block_pre", subtype="E.1",
        decided_at=60.0, written=61.0, host_applied=62.0, model_visible=63.0,
    )
    future_rows.append(
        _decision("d5", sid="s1", call_id="c-future", action="block_pre",
                  subtype="E.1", decided_at=80.0)
    )
    future_steps = steps + [
        _step("s1", "c7", 7, "file:a.py", ts=70.0, task_id="T1")
    ]
    run_a = mod.compute_intervention_telemetry(
        future_rows, future_steps, session_limits=limits_a
    )
    run_b = mod.compute_intervention_telemetry(
        future_rows, future_steps, session_limits=limits_b
    )

    def sig(report, cutoff: float):
        return [
            (d.delivery_id, d.decided_at, d.shadow_action, d.breaker_triggered,
             d.backoff_triggered, d.subtype_persisted_before,
             d.shadow_cooldown_turns, d.elapsed_ratio)
            for d in report.shadow.decisions
            if d.decided_at <= cutoff
        ]

    assert sig(base, 55.0) == sig(run_a, 55.0)
    assert sig(run_a, 55.0) == sig(run_b, 55.0)

    # Hard guardrail E.2 explicit constraint is retained even when breaker trips.
    steps2 = [
        _step("s2", f"c{i}", i, "file:a.py", ts=float(i * 10))
        for i in range(1, 6)
    ]
    rows2: list[Any] = []
    rows2 += _confirmed(
        "e1", sid="s2", call_id="c1", action="block_pre", subtype="E.2",
        decided_at=9.5, written=11.0, host_applied=12.0, model_visible=13.0,
    )
    rows2 += _confirmed(
        "e2", sid="s2", call_id="c2", action="block_pre", subtype="E.2",
        decided_at=19.5, written=21.0, host_applied=22.0, model_visible=23.0,
    )
    rows2.append(
        _decision("e3", sid="s2", call_id="c-x", action="block_pre",
                  subtype="E.2", decided_at=45.0,
                  reason_code="block_pre:explicit_user_constraint")
    )
    rep2 = mod.compute_intervention_telemetry(rows2, steps2)
    e3 = {d.delivery_id: d for d in rep2.shadow.decisions}["e3"]
    assert e3.breaker_triggered is True
    assert e3.hard_guardrail_retained is True
    assert e3.shadow_action == "block_pre"

    # Confirmed balance release (allow_on_persistence) counts only once executed.
    steps3 = [
        _step("s-bal", "b1", 1, "file:x.py", ts=5.0),
        _step("s-bal", "b2", 2, "file:x.py", ts=10.0),
        _step("s-bal", "b3", 3, "file:x.py", ts=25.0),
    ]
    rows3 = [
        _decision(None, sid="s-bal", turn="turn1", call_id="b1",
                  action="block_pre", subtype="E.3", decided_at=4.5,
                  allow_execution=True, balance_decision="allow_on_persistence"),
        _decision(None, sid="s-bal", turn="turn2", call_id="b2",
                  action="block_pre", subtype="E.3", decided_at=9.5,
                  allow_execution=True, balance_decision="allow_on_persistence"),
        _decision(None, sid="s-bal", turn="turn3", call_id="b3",
                  action="block_pre", subtype="E.3", decided_at=20.0),
    ]
    rep3 = mod.compute_intervention_telemetry(rows3, steps3)
    cur = [d for d in rep3.shadow.decisions if d.decided_at == 20.0][0]
    assert cur.subtype_persisted_before == 2
    assert cur.breaker_triggered is True
    assert cur.shadow_action == "observe_only"

    # Gap list must name concrete audit fields still missing.
    gaps = {g.field for g in base.audit_field_gaps}
    assert {"actor", "target_key", "trigger_step_seq", "turn_ordinal",
            "task_id"} <= gaps


def test_v3_shadow_backoff_uses_confirmed_count_and_preset_budget_only() -> None:
    mod = _load()
    rows: list[Any] = []
    for i in range(1, 5):
        rows += _confirmed(
            f"r{i}", sid="s3", turn=f"turn{i}", call_id=f"g{i}",
            action="remind_post", subtype="F.1", decided_at=float(i),
            allow_execution=True,
            written=i + 0.1, host_applied=i + 0.2, model_visible=i + 0.3,
        )
    rows.append(
        _decision("r5", sid="s3", turn="turn5", call_id="g5",
                  action="remind_post", subtype="F.1", decided_at=5.0,
                  allow_execution=True)
    )
    rows.append(
        _decision("r6", sid="s3", turn="turn5", call_id="g6",
                  action="remind_post", subtype="A.1", decided_at=5.5,
                  allow_execution=True)
    )
    # Baseline session: 2 reminders, current turn ordinal 4, base cooldown 2.
    rows += _confirmed(
        "b1", sid="s4", turn="turn1", call_id="g1", action="remind_post",
        subtype="F.1", decided_at=1.0, allow_execution=True,
        written=1.1, host_applied=1.2, model_visible=1.3,
    )
    rows += _confirmed(
        "b2", sid="s4", turn="turn2", call_id="g2", action="remind_post",
        subtype="F.1", decided_at=2.0, allow_execution=True,
        written=2.1, host_applied=2.2, model_visible=2.3,
    )
    rows.append(
        _decision(None, sid="s4", turn="turn3", call_id=None,
                  action="observe_only", subtype="F.1", decided_at=5.0,
                  allow_execution=True)
    )
    rows.append(
        _decision("b4", sid="s4", turn="turn4", call_id="g4",
                  action="remind_post", subtype="F.1", decided_at=10.0,
                  allow_execution=True)
    )
    # Elapsed-ratio sessions (preset budget only; final duration ignored).
    rows.append(
        _decision("e-71", sid="s5", call_id="g", action="guide_post",
                  subtype="F.1", decided_at=71.0, allow_execution=True)
    )
    rows.append(
        _decision("e-70", sid="s6", call_id="g", action="guide_post",
                  subtype="F.1", decided_at=70.0, allow_execution=True)
    )
    rows.append(
        _decision("e-nobudget", sid="s7", call_id="g", action="guide_post",
                  subtype="F.1", decided_at=95.0, allow_execution=True)
    )
    limits = {
        "s3": {"started_at": 0.0, "budget_seconds": 1000.0,
               "final_duration_seconds": 99999.0},
        "s5": {"started_at": 0.0, "budget_seconds": 100.0,
               "final_duration_seconds": 5000.0},
        "s6": {"started_at": 0.0, "budget_seconds": 100.0,
               "final_duration_seconds": 1.0},
        "s7": {"started_at": 0.0, "final_duration_seconds": 1000.0},
    }
    report = mod.compute_intervention_telemetry(rows, [], session_limits=limits)
    by_id = {d.delivery_id: d for d in report.shadow.decisions}

    r5 = by_id["r5"]
    assert r5.reminders_before == 4
    assert r5.backoff_triggered is True
    assert r5.shadow_cooldown_turns == 4
    assert r5.elapsed_ratio is not None and abs(r5.elapsed_ratio - 0.005) < 1e-9
    assert r5.suppressed_by_cooldown is True
    assert r5.shadow_action == "observe_only"

    r6 = by_id["r6"]
    assert r6.hard_guardrail_retained is True
    assert r6.backoff_triggered is True
    assert r6.shadow_cooldown_turns == 4
    assert r6.shadow_action == "remind_post"

    b4 = by_id["b4"]
    assert b4.reminders_before == 2
    assert b4.backoff_triggered is False
    assert b4.shadow_cooldown_turns == 2
    assert b4.suppressed_by_cooldown is False
    assert b4.shadow_action == "remind_post"

    e71 = by_id["e-71"]
    assert e71.backoff_triggered is True
    assert e71.elapsed_ratio is not None and abs(e71.elapsed_ratio - 0.71) < 1e-9
    assert e71.shadow_cooldown_turns == 4
    assert e71.shadow_action == "observe_only"

    e70 = by_id["e-70"]
    assert e70.backoff_triggered is False
    assert e70.elapsed_ratio is not None and abs(e70.elapsed_ratio - 0.7) < 1e-9
    assert e70.shadow_cooldown_turns == 2
    assert e70.shadow_action == "guide_post"

    e_nb = by_id["e-nobudget"]
    assert e_nb.elapsed_ratio is None
    assert e_nb.backoff_triggered is False
    assert e_nb.shadow_cooldown_turns == 2
    assert e_nb.shadow_action == "guide_post"
    assert "s7" in report.shadow.missing_budget_sessions
    assert "s5" not in report.shadow.missing_budget_sessions


def test_block_requires_explicit_non_execution_proof_and_not_allow_execution() -> None:
    mod = _load()
    rows: list[Any] = []
    steps: list[Any] = []

    def add(
        did: str,
        sid: str,
        *,
        non_execution_proven: bool | None,
        allow_execution: bool = False,
    ) -> None:
        rows.extend(
            _confirmed(
                did,
                sid=sid,
                call_id="c1",
                action="block_pre",
                subtype="A.1",
                allow_execution=allow_execution,
                non_execution_proven=non_execution_proven,
            )
        )
        steps.extend(
            _window_steps(sid, ["file:a.py", "file:a.py", "file:a.py", "file:a.py"])
        )

    add("np-missing", "s-np1", non_execution_proven=None)
    add("np-false", "s-np2", non_execution_proven=False)
    add("np-allowed", "s-np3", non_execution_proven=True, allow_execution=True)
    add("np-ok", "s-ok", non_execution_proven=True, allow_execution=False)

    report = mod.compute_intervention_telemetry(rows, steps)
    metric = report.retry_bypass
    assert metric.denominator == 1
    assert metric.numerator == 1
    assert metric.rate == 1.0
    assert metric.denominators["unconfirmed"] == 3
    by_id = {e.delivery_id: e for e in metric.evaluations}
    assert by_id["np-ok"].bucket == "eligible"
    for did in ("np-missing", "np-false", "np-allowed"):
        assert by_id[did].bucket == "unconfirmed"


def test_shadow_ignores_future_and_late_confirmed_facts() -> None:
    mod = _load()
    sid = "s-future"
    steps = [
        _step(sid, "c-rel", 1, "file:a.py", ts=15.0),
        _step(sid, "c-late", 2, "file:a.py", ts=20.0),
        _step(sid, "c-later", 3, "file:a.py", ts=60.0),
    ]
    rows: list[Any] = []
    # Receipts for the t=10 release arrive only at t=50..52.
    rows.extend(
        _confirmed(
            "rel-late",
            sid=sid,
            call_id="c-rel",
            action="block_pre",
            subtype="E.1",
            decided_at=10.0,
            allow_execution=True,
            balance_decision="allow_on_persistence",
            written=50.0,
            host_applied=51.0,
            model_visible=52.0,
            non_execution_proven=None,
        )
    )
    rows.append(
        _decision(
            "late-dec",
            sid=sid,
            call_id="c-late",
            action="block_pre",
            subtype="E.1",
            decided_at=20.0,
            non_execution_proven=True,
        )
    )
    rows.append(
        _decision(
            "later-dec",
            sid=sid,
            call_id="c-later",
            action="block_pre",
            subtype="E.1",
            decided_at=60.0,
            non_execution_proven=True,
        )
    )
    # Guidance confirmed well after the next decision must stay invisible.
    rows.extend(
        _confirmed(
            "guide-late",
            sid="s-guide",
            call_id="g1",
            action="guide_post",
            subtype="F.1",
            decided_at=10.0,
            allow_execution=True,
            written=40.0,
            host_applied=41.0,
            model_visible=42.0,
        )
    )
    rows.append(
        _decision(
            "guide-next",
            sid="s-guide",
            call_id="g2",
            action="guide_post",
            subtype="F.1",
            decided_at=30.0,
            allow_execution=True,
        )
    )

    report = mod.compute_intervention_telemetry(rows, steps)
    by_id = {d.delivery_id: d for d in report.shadow.decisions}
    assert by_id["late-dec"].subtype_persisted_before == 0
    assert by_id["late-dec"].breaker_triggered is False
    assert by_id["later-dec"].subtype_persisted_before == 1
    assert by_id["later-dec"].breaker_triggered is False
    assert by_id["guide-next"].reminders_before == 0
    assert by_id["guide-next"].suppressed_by_cooldown is False


def test_block_fallback_uses_audited_actor_target_trigger_seq_without_executed_call() -> None:
    mod = _load()
    rows: list[Any] = []
    steps: list[Any] = []

    # b1: rejected call never appears as an executed step; fallback fields
    # (actor/target_key/trigger_step_seq + non_execution_proven) locate window.
    rows += _confirmed(
        "b1", sid="s-b1", call_id="blocked-1", action="block_pre",
        subtype="A.1", decided_at=0.5, allow_execution=False,
        non_execution_proven=True, actor="main", target_key="file:a.py",
        trigger_step_seq=1,
    )
    steps += [
        _step("s-b1", "pre", 1, "file:a.py"),
        _step("s-b1", "x2", 2, "file:a.py"),
        _step("s-b1", "x3", 3, "file:b.py"),
        _step("s-b1", "x4", 4, "file:c.py"),
    ]

    # b2: same fallback with no same-target retry in the 3-step window.
    rows += _confirmed(
        "b2", sid="s-b2", call_id="blocked-2", action="block_pre",
        subtype="A.1", decided_at=0.5, allow_execution=False,
        non_execution_proven=True, actor="main", target_key="file:z.py",
        trigger_step_seq=0,
    )
    steps += [
        _step("s-b2", "n1", 1, "file:a.py"),
        _step("s-b2", "n2", 2, "file:b.py"),
        _step("s-b2", "n3", 3, "file:c.py"),
        _step("s-b2", "n4", 4, "file:d.py"),
    ]

    # b3: confirmation is at t=12; the t=5 step before confirmation must not
    # enter the window even though its seq is after trigger_step_seq.
    rows += _confirmed(
        "b3", sid="s-b3", call_id="blocked-3", action="block_pre",
        subtype="A.1", decided_at=9.0, allow_execution=False,
        non_execution_proven=True, actor="main", target_key="file:a.py",
        trigger_step_seq=0, written=10.0, host_applied=11.0,
        model_visible=12.0,
    )
    steps += [
        _step("s-b3", "t1", 1, "file:a.py", ts=5.0),
        _step("s-b3", "t2", 2, "file:b.py", ts=13.0),
        _step("s-b3", "t3", 3, "file:c.py", ts=14.0),
        _step("s-b3", "t4", 4, "file:d.py", ts=15.0),
    ]

    # Missing fallback fields stay missing_fields; never guessed.
    rows += _confirmed(
        "b-missing-target", sid="s-bm1", call_id="blocked-4",
        action="block_pre", subtype="A.1", decided_at=0.5,
        allow_execution=False, non_execution_proven=True, actor="main",
        target_key=None, trigger_step_seq=1,
    )
    steps += [
        _step("s-bm1", "p1", 1, "file:a.py"),
        _step("s-bm1", "p2", 2, "file:a.py"),
        _step("s-bm1", "p3", 3, "file:a.py"),
        _step("s-bm1", "p4", 4, "file:a.py"),
    ]
    rows += _confirmed(
        "b-missing-seq", sid="s-bm2", call_id="blocked-5",
        action="block_pre", subtype="A.1", decided_at=0.5,
        allow_execution=False, non_execution_proven=True, actor="main",
        target_key="file:a.py", trigger_step_seq=None,
    )
    steps += [
        _step("s-bm2", "q1", 1, "file:a.py"),
        _step("s-bm2", "q2", 2, "file:a.py"),
        _step("s-bm2", "q3", 3, "file:a.py"),
        _step("s-bm2", "q4", 4, "file:a.py"),
    ]

    # Without explicit non_execution_proven=True the block stays unconfirmed.
    rows += _confirmed(
        "b-unproven", sid="s-bu", call_id="blocked-6", action="block_pre",
        subtype="A.1", decided_at=0.5, allow_execution=False,
        non_execution_proven=None, actor="main", target_key="file:a.py",
        trigger_step_seq=1,
    )
    steps += [
        _step("s-bu", "r1", 1, "file:a.py"),
        _step("s-bu", "r2", 2, "file:a.py"),
        _step("s-bu", "r3", 3, "file:a.py"),
        _step("s-bu", "r4", 4, "file:a.py"),
    ]

    report = mod.compute_intervention_telemetry(rows, steps)
    metric = report.retry_bypass
    assert metric.denominator == 3
    assert metric.numerator == 1
    assert metric.rate == 1 / 3
    den = metric.denominators
    assert den["eligible"] == 3
    assert den["missing_fields"] == 2
    assert den["unconfirmed"] == 1
    by_id = {e.delivery_id: e for e in metric.evaluations}
    assert by_id["b1"].event == "bypass"
    assert by_id["b2"].event == "no_bypass"
    assert by_id["b3"].event == "no_bypass"
    assert by_id["b-missing-target"].bucket == "missing_fields"
    assert by_id["b-missing-target"].detail == "anchor_step_missing"
    assert by_id["b-missing-seq"].detail == "anchor_step_missing"
    assert by_id["b-unproven"].bucket == "unconfirmed"
    assert by_id["b-unproven"].detail == "non_execution_unproven"


def test_guidance_without_executed_anchor_reuses_provable_trigger_fallback() -> None:
    mod = _load()
    rows: list[Any] = []
    steps: list[Any] = []

    rows += _confirmed(
        "g1", sid="s-gfb1", call_id="blocked-g1", action="remind_post",
        subtype="F.1", decided_at=0.5, allow_execution=True,
        non_execution_proven=None, actor="main", target_key="file:a.py",
        trigger_step_seq=1,
    )
    steps += [
        _step("s-gfb1", "pre", 1, "file:a.py"),
        _step("s-gfb1", "x2", 2, "file:b.py"),
        _step("s-gfb1", "x3", 3, "file:c.py"),
        _step("s-gfb1", "x4", 4, "file:d.py"),
    ]

    rows += _confirmed(
        "g2", sid="s-gfb2", call_id="blocked-g2", action="guide_post",
        subtype="F.2", decided_at=0.5, allow_execution=True,
        non_execution_proven=None, actor="main", target_key="file:a.py",
        trigger_step_seq=1,
    )
    steps += [
        _step("s-gfb2", "pre", 1, "file:a.py"),
        _step("s-gfb2", "y2", 2, "file:b.py"),
        _step("s-gfb2", "y3", 3, "file:a.py"),
        _step("s-gfb2", "y4", 4, "file:d.py"),
    ]

    rows += _confirmed(
        "g-missing", sid="s-gfb3", call_id="blocked-g3", action="remind_post",
        subtype="F.1", decided_at=0.5, allow_execution=True,
        non_execution_proven=None, actor="main", target_key="file:a.py",
        trigger_step_seq=None,
    )
    steps += [
        _step("s-gfb3", "z1", 1, "file:a.py"),
        _step("s-gfb3", "z2", 2, "file:a.py"),
        _step("s-gfb3", "z3", 3, "file:a.py"),
        _step("s-gfb3", "z4", 4, "file:a.py"),
    ]

    report = mod.compute_intervention_telemetry(rows, steps)
    metric = report.loop_break
    assert metric.denominator == 2
    assert metric.numerator == 1
    assert metric.rate == 0.5
    assert metric.denominators["missing_fields"] == 1
    by_id = {e.delivery_id: e for e in metric.evaluations}
    assert by_id["g1"].event == "break"
    assert by_id["g2"].event == "no_break"
    assert by_id["g-missing"].bucket == "missing_fields"
    assert by_id["g-missing"].detail == "anchor_step_missing"


def test_v3_shadow_prefers_authoritative_turn_ordinal_over_turn_id() -> None:
    mod = _load()
    rows: list[Any] = []
    rows += _confirmed(
        "o1", sid="s-ord", turn="same-turn", turn_ordinal=1, call_id="g1",
        action="remind_post", subtype="F.1", decided_at=1.0,
        allow_execution=True, written=1.1, host_applied=1.2,
        model_visible=1.3,
    )
    rows.append(
        _decision(
            "o2", sid="s-ord", turn="same-turn", turn_ordinal=4,
            call_id="g2", action="remind_post", subtype="F.1",
            decided_at=5.0, allow_execution=True,
        )
    )
    report = mod.compute_intervention_telemetry(rows, [])
    by_id = {d.delivery_id: d for d in report.shadow.decisions}
    o2 = by_id["o2"]
    # Authoritative turn_ordinal 4 vs prior 1: gap 3 >= cooldown 2.
    assert o2.suppressed_by_cooldown is False
    assert o2.shadow_cooldown_turns == 2
    assert o2.shadow_action == "remind_post"


def test_same_delivery_id_across_session_or_actor_is_not_merged() -> None:
    mod = _load()
    rows: list[Any] = []
    steps: list[Any] = []

    base_s1 = _decision(
        "dup-sess", sid="s1", call_id="c1",
        non_execution_proven=True, actor="main",
    )
    rows += [base_s1, _receipt_rows(base_s1)[0]]
    base_s2 = _decision(
        "dup-sess", sid="s2", call_id="c1",
        non_execution_proven=True, actor="main",
    )
    rows += [base_s2, *_receipt_rows(base_s2)]
    steps += _window_steps(
        "s1", ["file:a.py", "file:b.py", "file:c.py", "file:d.py"]
    )
    steps += _window_steps(
        "s2", ["file:a.py", "file:b.py", "file:c.py", "file:d.py"]
    )

    base_a = _decision(
        "dup-actor", sid="s3", call_id="ca1",
        non_execution_proven=True, actor="main",
    )
    rows += [base_a, *_receipt_rows(base_a)]
    base_b = _decision(
        "dup-actor", sid="s3", call_id="cb1",
        non_execution_proven=True, actor="other",
    )
    rows += [base_b, *_receipt_rows(base_b)]
    steps += [
        _step("s3", "ca1", 1, "file:a.py", actor="main"),
        _step("s3", "xa", 2, "file:b.py", actor="main"),
        _step("s3", "xb", 3, "file:c.py", actor="main"),
        _step("s3", "xc", 4, "file:d.py", actor="main"),
        _step("s3", "cb1", 1, "file:a.py", actor="other"),
        _step("s3", "ya", 2, "file:b.py", actor="other"),
        _step("s3", "yb", 3, "file:c.py", actor="other"),
        _step("s3", "yc", 4, "file:d.py", actor="other"),
    ]

    report = mod.compute_intervention_telemetry(rows, steps)
    metric = report.retry_bypass
    assert metric.denominator == 3
    assert metric.numerator == 0
    assert metric.denominators["unconfirmed"] == 1
    pending = [e for e in metric.evaluations if e.bucket == "unconfirmed"]
    assert len(pending) == 1
    assert pending[0].session_id == "s1"
    assert pending[0].detail == "receipts_incomplete"
