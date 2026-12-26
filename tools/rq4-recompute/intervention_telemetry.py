"""C7 read-only offline intervention telemetry calculator (no I/O, no API).

Inputs are already-collected, synthetic or exported telemetry:

* ``audit_rows``: raw rows in ``GovernanceAuditRecord.to_dict()`` JSONL schema
  (append-only snapshots; the latest state is rebuilt per ``delivery_id``).
  Confirmation requires receipt rows with ``reason_code == "receipt"`` for all
  three stages ``written`` / ``host_applied`` / ``model_visible``; legacy
  ``reason_code == "legacy_unverified"`` rows never confirm.  A ``correction``
  row or a conflict reason invalidates the delivery.
* ``tool_steps``: real tool steps, each a mapping with ``session_id``,
  ``actor``, ``call_id``, ``seq`` (int, unique per session+actor), ``target``
  (canonical resource key or ``None``), ``ts`` (float), optional ``task_id``
  and optional ``executed`` (False rows are ignored).

Two primary metrics are reported separately from their denominators:

1. retry-bypass rate for confirmed blocking deliveries: among the next 3 real
   tool steps of the same ``(session_id, actor)`` stream, any step with the
   same target as the intervened call;
2. loop-break rate for confirmed guidance reminders: none of the next 3 real
   steps repeats the target.

Unconfirmed, insufficient-window, missing-field, contradicted and technical
error cases stay in their own denominator buckets and are never counted as a
success or as ``0``; a zero denominator yields ``rate = None``.

``V3`` shadow evaluation reuses only facts known strictly before each
decision's ``decided_at``: confirmed releases/ignores observed before now,
confirmed reminder send count, and elapsed time against a *preset* budget.
Future rows and final actual duration are never read.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

RECEIPT_STAGES = ("written", "host_applied", "model_visible")
RECEIPT_FIELDS = tuple(f"{stage}_at" for stage in RECEIPT_STAGES)
BLOCKING_ACTIONS = frozenset({"block_pre", "cancel_in_flight"})
GUIDANCE_ACTIONS = frozenset({"remind_post", "guide_post"})
DELIVERY_ACTIONS = BLOCKING_ACTIONS | GUIDANCE_ACTIONS
OBSERVE_ACTION = "observe_only"
CORRECTION_REASONS = frozenset(
    {
        "execution_contradicted",
        "evidence_conflict",
        "delivery_withdrawn",
        "invalid_evidence",
    }
)
# Paper classes: redundancy (hard) and low-efficiency (pausable guidance).
HARD_REDUNDANCY_SUBTYPES = frozenset({"A.1", "B.1", "C.1", "C.2", "D.1"})
LOW_EFFICIENCY_SUBTYPES = frozenset(
    {"A.2", "F.1", "F.2", "F.3", "F.4", "F.5", "F.6"}
)
HARD_GUARDRAIL_SUBTYPES = frozenset({"E.2"})
BUCKETS = (
    "eligible",
    "unconfirmed",
    "window_insufficient",
    "missing_fields",
    "technical_error",
    "contradicted",
    "non_intervention",
)


def _is_number(value: object) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _is_text(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


@dataclass(frozen=True)
class FieldGap:
    """One audit/telemetry field still missing for a fuller calculation."""

    field: str
    format: str
    purpose: str


AUDIT_FIELD_GAPS: tuple[FieldGap, ...] = (
    FieldGap(
        "actor",
        "非空字符串（如 'main'），每条 audit 决策行必填",
        "按 (session_id, actor) 有序定位干预后的真实工具步骤，不再仅靠 call_id 连接",
    ),
    FieldGap(
        "target_key",
        "非空规范资源键（如 'file:src/a.py' 或 'shell:<cwd>'），决策行必填",
        "评估无 call_id 的 reply/turn_end 干预以及同目标重试/打破判定",
    ),
    FieldGap(
        "trigger_step_seq",
        "int，会话内该 actor 真实工具步骤单调序号（0 起），决策行必填",
        "直接锚定干预时点后 3 步窗口，避免时间戳/连接缺失",
    ),
    FieldGap(
        "turn_ordinal",
        "int，会话内按首次出现递增的轮次序号（1 起），决策行必填",
        "V3 shadow 冷却轮次 2→4 判断，避免依赖 turn_id 字符串",
    ),
    FieldGap(
        "task_id",
        "非空字符串，写入决策行或工具步骤遥测",
        "受影响 task 记录及事后 P2F/超时交集；当前只能从步骤遥测取得",
    ),
    FieldGap(
        "non_execution_proven",
        "bool，拒绝类交付汇总行必填为 true",
        "BLOCK_PRE/CANCEL 拒绝是否被明确证明未执行；缺少显式 true 时不计为有效阻断",
    ),
    FieldGap(
        "elapsed_seconds_at_decision / budget_seconds",
        "float 秒；决策行或 session_limits 显式提供预设值",
        "V3 shadow 只用决策时已用时与预设时限，禁止最终实际时长参与",
    ),
)


@dataclass
class _MergedDelivery:
    delivery_id: str
    order: int
    key: tuple[str, str, str] = ("", "", "")
    session_id: str | None = None
    turn_id: str | None = None
    call_id: str | None = None
    attempt_id: str | None = None
    action: str | None = None
    subtype: str | None = None
    decided_at: float | None = None
    allow_execution: bool | None = None
    balance_decision: str | None = None
    reason_code: str | None = None
    task_id: str | None = None
    actor_opt: str | None = None
    target_key_opt: str | None = None
    trigger_seq_opt: int | None = None
    turn_ordinal_opt: int | None = None
    receipts: set[str] = field(default_factory=set)
    receipt_times: dict[str, float] = field(default_factory=dict)
    confirm_time: float | None = None
    contradicted: bool = False
    unknown_unstarted: bool = False
    non_execution_proven: bool | None = None
    legacy_seen: bool = False
    first_action_seen: bool = False


@dataclass(frozen=True)
class _DecisionPoint:
    delivery_id: str | None
    delivery_key: tuple[str, str, str] | None
    session_id: str
    turn_id: str | None
    action: str | None
    subtype: str | None
    decided_at: float
    reason_code: str | None
    allow_execution: bool | None
    balance_decision: str | None
    call_id: str | None
    order: int
    turn_ordinal: int | None = None


@dataclass(frozen=True)
class _Step:
    session_id: str
    actor: str
    call_id: str
    seq: int
    ts: float | None
    target: str | None
    task_id: str | None


@dataclass
class _StepIndex:
    streams: dict[tuple[str, str], list[_Step]]
    invalid_streams: set[tuple[str, str]]
    by_call: dict[tuple[str, str], list[_Step]]


@dataclass(frozen=True)
class _Analysis:
    anchor_target: str
    window: tuple[_Step, ...]
    same_target: bool


@dataclass(frozen=True)
class DeliveryEvaluation:
    delivery_id: str
    family: str | None
    action: str | None
    subtype: str | None
    session_id: str | None
    bucket: str
    event: str | None
    detail: str | None
    task_id: str | None
    window_call_ids: tuple[str, ...]


@dataclass(frozen=True)
class MetricReport:
    numerator: int
    denominator: int
    rate: float | None
    denominators: dict[str, int]
    evaluations: tuple[DeliveryEvaluation, ...]


@dataclass(frozen=True)
class AffectedTask:
    task_id: str | None
    session_id: str | None
    delivery_ids: tuple[str, ...]
    bypass_count: int
    no_bypass_count: int
    break_count: int
    no_break_count: int
    unevaluated_count: int


@dataclass(frozen=True)
class OutcomeIntersections:
    affected_task_ids: tuple[str, ...]
    p2f_task_ids: tuple[str, ...]
    timeout_task_ids: tuple[str, ...]
    p2f_and_timeout_task_ids: tuple[str, ...]
    counts: dict[str, int]


@dataclass(frozen=True)
class ShadowDecision:
    delivery_id: str | None
    session_id: str
    decision_index: int
    decided_at: float
    subtype: str | None
    original_action: str | None
    shadow_action: str | None
    breaker_triggered: bool
    backoff_triggered: bool
    shadow_cooldown_turns: int
    elapsed_ratio: float | None
    reminders_before: int
    subtype_persisted_before: int
    hard_guardrail_retained: bool
    suppressed_by_cooldown: bool
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class ShadowReport:
    decisions: tuple[ShadowDecision, ...]
    missing_budget_sessions: tuple[str, ...]
    missing_start_sessions: tuple[str, ...]


@dataclass(frozen=True)
class TelemetryReport:
    retry_bypass: MetricReport
    loop_break: MetricReport
    denominators_retry_bypass: dict[str, int]
    denominators_loop_break: dict[str, int]
    affected_tasks: tuple[AffectedTask, ...]
    posthoc_intersections: OutcomeIntersections
    shadow: ShadowReport
    audit_field_gaps: tuple[FieldGap, ...]
    missing_field_counts: dict[str, int]
    errors: tuple[str, ...]


def _merge_audit(
    audit_rows: Sequence[Any],
    errors: list[str],
    counts: dict[str, int],
) -> tuple[list[_MergedDelivery], list[_DecisionPoint]]:
    groups: dict[str, list[tuple[int, Mapping[str, Any]]]] = {}
    loose: list[_DecisionPoint] = []
    for idx, raw in enumerate(audit_rows):
        if not isinstance(raw, Mapping):
            errors.append(f"audit_row_not_mapping:{idx}")
            counts["audit_rows_not_mapping"] = (
                counts.get("audit_rows_not_mapping", 0) + 1
            )
            continue
        did_raw = raw.get("delivery_id")
        if did_raw is None:
            action = raw.get("policy_action")
            if _is_text(action):
                sid = raw.get("session_id")
                decided = raw.get("decided_at")
                if _is_text(sid) and _is_number(decided):
                    loose.append(_point_from(None, None, raw, idx))
                else:
                    errors.append(f"decision_row_incomplete:{idx}")
            continue
        if not _is_text(did_raw):
            errors.append(f"delivery_id_invalid:{idx}")
            continue
        groups.setdefault(str(did_raw), []).append((idx, raw))

    deliveries: list[_MergedDelivery] = []
    for did, items in groups.items():
        sids = {
            str(row["session_id"])
            for _, row in items
            if _is_text(row.get("session_id"))
        }
        actors = {
            str(row["actor"]) for _, row in items if _is_text(row.get("actor"))
        }
        # A delivery id reused across sessions/actors denotes distinct deliveries.
        split = len(sids) > 1 or len(actors) > 1
        buckets: dict[tuple[str, str], _MergedDelivery] = {}
        for idx, row in items:
            sid_raw = row.get("session_id")
            actor_raw = row.get("actor")
            sid = str(sid_raw) if _is_text(sid_raw) else ""
            actor = str(actor_raw) if _is_text(actor_raw) else ""
            ident = (sid, actor) if split else ("", "")
            merged = buckets.get(ident)
            if merged is None:
                key = (did, ident[0], ident[1])
                merged = _MergedDelivery(delivery_id=did, order=idx, key=key)
                buckets[ident] = merged
            _merge_row(merged, row)
        deliveries.extend(buckets.values())
    deliveries.sort(key=lambda item: item.order)

    points: list[_DecisionPoint] = list(loose)
    for merged in deliveries:
        if merged.action is None:
            continue
        if merged.decided_at is None or not _is_text(merged.session_id):
            errors.append(f"delivery_decision_incomplete:{merged.delivery_id}")
            continue
        points.append(
            _point_from(merged.delivery_id, merged.key, merged, merged.order)
        )
    return deliveries, points


def _point_from(
    delivery_id: str | None,
    delivery_key: tuple[str, str, str] | None,
    source: Any,
    order: int,
) -> _DecisionPoint:
    if isinstance(source, Mapping):
        get = source.get
    else:
        get = lambda key, default=None: getattr(source, key, default)
    turned = get("turn_id")
    call_id = get("call_id") or get("attempt_id")
    decided = get("decided_at")
    turn_ordinal_raw = (
        source.get("turn_ordinal")
        if isinstance(source, Mapping)
        else getattr(source, "turn_ordinal_opt", None)
    )
    turn_ordinal = (
        int(turn_ordinal_raw)
        if isinstance(turn_ordinal_raw, int)
        and not isinstance(turn_ordinal_raw, bool)
        else None
    )
    return _DecisionPoint(
        delivery_id=delivery_id,
        delivery_key=delivery_key,
        session_id=str(get("session_id") or ""),
        turn_id=turned if _is_text(turned) else None,
        action=get("policy_action") if isinstance(source, Mapping) else get("action"),
        subtype=get("policy_subtype")
        if isinstance(source, Mapping)
        else get("subtype"),
        decided_at=float(decided),
        reason_code=get("reason_code")
        if isinstance(source, Mapping)
        else get("reason_code"),
        allow_execution=get("allow_execution"),
        balance_decision=get("balance_decision"),
        call_id=call_id if _is_text(call_id) else None,
        order=order,
        turn_ordinal=turn_ordinal,
    )


def _merge_row(merged: _MergedDelivery, row: Mapping[str, Any]) -> None:
    if not _is_text(merged.session_id) and _is_text(row.get("session_id")):
        merged.session_id = str(row["session_id"])
    if not _is_text(merged.turn_id) and _is_text(row.get("turn_id")):
        merged.turn_id = str(row["turn_id"])
    if not _is_text(merged.task_id) and _is_text(row.get("task_id")):
        merged.task_id = str(row["task_id"])
    if not _is_text(merged.actor_opt) and _is_text(row.get("actor")):
        merged.actor_opt = str(row["actor"])
    if not _is_text(merged.target_key_opt) and _is_text(row.get("target_key")):
        merged.target_key_opt = str(row["target_key"])
    if merged.trigger_seq_opt is None and isinstance(
        row.get("trigger_step_seq"), int
    ) and not isinstance(row.get("trigger_step_seq"), bool):
        merged.trigger_seq_opt = int(row["trigger_step_seq"])
    if merged.turn_ordinal_opt is None and isinstance(
        row.get("turn_ordinal"), int
    ) and not isinstance(row.get("turn_ordinal"), bool):
        merged.turn_ordinal_opt = int(row["turn_ordinal"])
    proven = row.get("non_execution_proven")
    if isinstance(proven, bool) and merged.non_execution_proven is None:
        merged.non_execution_proven = proven

    action = row.get("policy_action")
    if not merged.first_action_seen and _is_text(action):
        merged.first_action_seen = True
        merged.action = str(action)
        subtype = row.get("policy_subtype") or row.get("raw_subtype")
        merged.subtype = str(subtype) if _is_text(subtype) else None
        decided = row.get("decided_at")
        merged.decided_at = float(decided) if _is_number(decided) else None
        allow = row.get("allow_execution")
        merged.allow_execution = allow if isinstance(allow, bool) else None
        balance = row.get("balance_decision")
        merged.balance_decision = str(balance) if _is_text(balance) else None
        reason = row.get("reason_code")
        merged.reason_code = str(reason) if _is_text(reason) else None
        call_id = row.get("call_id") or row.get("attempt_id")
        merged.call_id = str(call_id) if _is_text(call_id) else None
        attempt_id = row.get("attempt_id")
        merged.attempt_id = (
            str(attempt_id) if _is_text(attempt_id) else None
        )

    stage = row.get("receipt_stage")
    reason_code = row.get("reason_code")
    if stage in RECEIPT_STAGES and reason_code == "receipt":
        value = row.get(f"{stage}_at")
        if _is_number(value):
            merged.receipts.add(str(stage))
            merged.receipt_times[str(stage)] = float(value)
            if (
                merged.receipts == set(RECEIPT_STAGES)
                and merged.confirm_time is None
            ):
                merged.confirm_time = max(
                    merged.receipt_times[s] for s in RECEIPT_STAGES
                )
    elif stage == "correction" or (
        _is_text(reason_code) and str(reason_code) in CORRECTION_REASONS
    ):
        merged.contradicted = True
    elif stage == "unstarted":
        if reason_code == "unknown_unstarted":
            merged.unknown_unstarted = True
    elif reason_code == "legacy_unverified":
        merged.legacy_seen = True


def _build_step_index(
    tool_steps: Sequence[Any],
    errors: list[str],
    counts: dict[str, int],
) -> _StepIndex:
    parsed: list[_Step] = []
    for idx, raw in enumerate(tool_steps):
        if not isinstance(raw, Mapping):
            errors.append(f"step_not_mapping:{idx}")
            counts["steps_not_mapping"] = counts.get("steps_not_mapping", 0) + 1
            continue
        if raw.get("executed", True) is False:
            continue
        sid = raw.get("session_id")
        actor = raw.get("actor")
        call_id = raw.get("call_id")
        seq = raw.get("seq")
        if (
            not _is_text(sid)
            or not _is_text(actor)
            or not _is_text(call_id)
            or not isinstance(seq, int)
            or isinstance(seq, bool)
        ):
            errors.append(f"step_invalid:{idx}")
            counts["steps_invalid"] = counts.get("steps_invalid", 0) + 1
            continue
        target_raw = raw.get("target")
        target = (
            target_raw.strip()
            if _is_text(target_raw)
            else None
        )
        ts_raw = raw.get("ts")
        ts = float(ts_raw) if _is_number(ts_raw) else None
        task_raw = raw.get("task_id")
        task_id = str(task_raw) if _is_text(task_raw) else None
        parsed.append(
            _Step(
                session_id=str(sid),
                actor=str(actor),
                call_id=str(call_id),
                seq=int(seq),
                ts=ts,
                target=target,
                task_id=task_id,
            )
        )
    streams: dict[tuple[str, str], list[_Step]] = {}
    by_call: dict[tuple[str, str], list[_Step]] = {}
    for step in parsed:
        streams.setdefault((step.session_id, step.actor), []).append(step)
        by_call.setdefault((step.session_id, step.call_id), []).append(step)
    invalid_streams: set[tuple[str, str]] = set()
    for key, stream in streams.items():
        stream.sort(key=lambda item: item.seq)
        seqs = [item.seq for item in stream]
        if len(seqs) != len(set(seqs)):
            invalid_streams.add(key)
            counts["stream_duplicate_seq"] = (
                counts.get("stream_duplicate_seq", 0) + 1
            )
    return _StepIndex(streams=streams, invalid_streams=invalid_streams, by_call=by_call)


def _fallback_anchor(
    merged: _MergedDelivery,
    index: _StepIndex,
    window_steps: int,
    missing_detail: str,
) -> tuple[str | None, tuple[_Step, ...], str | None, str | None]:
    if not (
        _is_text(merged.actor_opt)
        and merged.trigger_seq_opt is not None
        and _is_text(merged.target_key_opt)
    ):
        return None, (), "missing_fields", missing_detail
    stream_key = (str(merged.session_id), str(merged.actor_opt))
    if stream_key in index.invalid_streams:
        return None, (), "technical_error", "stream_duplicate_seq"
    stream = index.streams.get(stream_key, [])
    candidates = [
        step for step in stream if step.seq > merged.trigger_seq_opt
    ]
    if merged.confirm_time is not None:
        candidates = [
            step
            for step in candidates
            if step.ts is None or step.ts >= merged.confirm_time
        ]
    window = tuple(candidates[:window_steps])
    return _finish_window(str(merged.target_key_opt), window, window_steps)


def _anchor(
    merged: _MergedDelivery,
    index: _StepIndex,
    window_steps: int,
) -> tuple[str | None, tuple[_Step, ...], str | None, str | None]:
    """Resolve the anchor target and the next real steps in the actor stream."""

    call_id = merged.call_id or merged.attempt_id
    if not _is_text(call_id):
        return _fallback_anchor(
            merged, index, window_steps, "missing_call_id"
        )

    matches = index.by_call.get((str(merged.session_id), str(call_id)), [])
    if not matches:
        return _fallback_anchor(
            merged, index, window_steps, "anchor_step_missing"
        )
    if len(matches) > 1:
        return None, (), "technical_error", "anchor_call_ambiguous"
    anchor_step = matches[0]
    stream_key = (anchor_step.session_id, anchor_step.actor)
    if stream_key in index.invalid_streams:
        return None, (), "technical_error", "stream_duplicate_seq"
    if anchor_step.target is None:
        return None, (), "missing_fields", "anchor_target_missing"
    stream = index.streams.get(stream_key, [])
    window = tuple(
        step for step in stream if step.seq > anchor_step.seq
    )[:window_steps]
    return _finish_window(anchor_step.target, window, window_steps)


def _finish_window(
    anchor_target: str, window: tuple[_Step, ...], window_steps: int
) -> tuple[str | None, tuple[_Step, ...], str | None, str | None]:
    if len(window) < window_steps:
        return anchor_target, window, "window_insufficient", "window_insufficient"
    if any(step.target is None for step in window):
        return anchor_target, window, "missing_fields", "window_target_missing"
    return anchor_target, window, None, None


def _evaluate_delivery(
    merged: _MergedDelivery,
    index: _StepIndex,
    window_steps: int,
    counts: dict[str, int],
) -> tuple[DeliveryEvaluation, _Analysis | None]:
    def record(
        bucket: str,
        event: str | None,
        detail: str | None,
        family: str | None,
        analysis: _Analysis | None = None,
        task_id: str | None = None,
    ) -> tuple[DeliveryEvaluation, _Analysis | None]:
        if bucket in {"missing_fields", "technical_error", "unconfirmed",
                      "window_insufficient", "contradicted"}:
            counts[detail or bucket] = counts.get(detail or bucket, 0) + 1
        window_ids = tuple(step.call_id for step in (analysis.window if analysis else ()))
        evaluation = DeliveryEvaluation(
            delivery_id=merged.delivery_id,
            family=family,
            action=merged.action,
            subtype=merged.subtype,
            session_id=merged.session_id,
            bucket=bucket,
            event=event,
            detail=detail,
            task_id=task_id if task_id is not None else merged.task_id,
            window_call_ids=window_ids,
        )
        return evaluation, analysis

    if not merged.first_action_seen or merged.action is None:
        return record("missing_fields", None, "missing_decision_row", None)
    if merged.action == OBSERVE_ACTION:
        return record("non_intervention", None, "observe_only", None)
    if merged.action not in DELIVERY_ACTIONS:
        return record(
            "technical_error", None, f"unknown_action:{merged.action}", "unknown"
        )
    family = "block" if merged.action in BLOCKING_ACTIONS else "guidance"
    if not _is_text(merged.session_id):
        return record("missing_fields", None, "missing_session_id", family)
    if merged.decided_at is None:
        return record("missing_fields", None, "missing_decided_at", family)
    if merged.contradicted:
        return record("contradicted", None, "contradicted", family)
    if merged.receipts != set(RECEIPT_STAGES):
        detail = "legacy_only" if merged.legacy_seen else "receipts_incomplete"
        return record("unconfirmed", None, detail, family)
    if merged.unknown_unstarted:
        return record("unconfirmed", None, "unstarted_unknown", family)
    if merged.allow_execution is None:
        return record("missing_fields", None, "missing_allow_execution", family)
    if family == "block":
        if merged.allow_execution is True:
            return record("unconfirmed", None, "execution_allowed", family)
        if merged.non_execution_proven is not True:
            return record("unconfirmed", None, "non_execution_unproven", family)

    anchor_target, window, error_bucket, detail = _anchor(
        merged, index, window_steps
    )
    if error_bucket is not None or anchor_target is None:
        return record(
            error_bucket or "missing_fields", None, detail, family
        )
    same_target = any(step.target == anchor_target for step in window)
    analysis = _Analysis(
        anchor_target=anchor_target, window=window, same_target=same_target
    )
    if family == "block":
        event = "bypass" if same_target else "no_bypass"
    else:
        event = "break" if not same_target else "no_break"
    task_id = None
    # Re-resolve the anchor task_id from the matched real step.
    call_id = merged.call_id or merged.attempt_id
    if _is_text(call_id):
        matches = index.by_call.get((str(merged.session_id), str(call_id)), [])
        if len(matches) == 1 and matches[0].task_id:
            task_id = matches[0].task_id
    if task_id is None and merged.task_id:
        task_id = merged.task_id
    return record(
        "eligible", event, None, family, analysis=analysis, task_id=task_id
    )


def _metric(
    family: str,
    evaluations: list[DeliveryEvaluation],
    shared_technical: int,
) -> MetricReport:
    counts = {bucket: 0 for bucket in BUCKETS}
    for evaluation in evaluations:
        counts[evaluation.bucket] = counts.get(evaluation.bucket, 0) + 1
    counts["technical_error"] += shared_technical
    eligible = counts["eligible"]
    wanted = "bypass" if family == "block" else "break"
    numerator = sum(
        1
        for evaluation in evaluations
        if evaluation.bucket == "eligible" and evaluation.event == wanted
    )
    return MetricReport(
        numerator=numerator,
        denominator=eligible,
        rate=(numerator / eligible) if eligible else None,
        denominators=counts,
        evaluations=tuple(evaluations),
    )


def _affected_tasks(
    evaluations: Sequence[DeliveryEvaluation],
) -> tuple[AffectedTask, ...]:
    grouped: dict[tuple[str | None, str | None], dict[str, Any]] = {}
    for evaluation in evaluations:
        key = (evaluation.task_id, evaluation.session_id)
        slot = grouped.setdefault(
            key,
            {
                "delivery_ids": [],
                "bypass": 0,
                "no_bypass": 0,
                "break": 0,
                "no_break": 0,
                "unevaluated": 0,
            },
        )
        slot["delivery_ids"].append(evaluation.delivery_id)
        if evaluation.event == "bypass":
            slot["bypass"] += 1
        elif evaluation.event == "no_bypass":
            slot["no_bypass"] += 1
        elif evaluation.event == "break":
            slot["break"] += 1
        elif evaluation.event == "no_break":
            slot["no_break"] += 1
        else:
            slot["unevaluated"] += 1
    tasks = [
        AffectedTask(
            task_id=key[0],
            session_id=key[1],
            delivery_ids=tuple(slot["delivery_ids"]),
            bypass_count=slot["bypass"],
            no_bypass_count=slot["no_bypass"],
            break_count=slot["break"],
            no_break_count=slot["no_break"],
            unevaluated_count=slot["unevaluated"],
        )
        for key, slot in grouped.items()
    ]
    tasks.sort(key=lambda task: (task.task_id or "", task.session_id or ""))
    return tuple(tasks)


def _posthoc_intersections(
    tasks: Sequence[AffectedTask],
    task_outcomes: Mapping[str, Any] | None,
    errors: list[str],
) -> OutcomeIntersections:
    outcomes = task_outcomes or {}
    affected_ids: list[str] = []
    p2f: list[str] = []
    timeout: list[str] = []
    both: list[str] = []
    invalid = 0
    for task in tasks:
        if task.task_id is None:
            continue
        affected_ids.append(task.task_id)
        raw = outcomes.get(task.task_id)
        if raw is None:
            continue
        if not isinstance(raw, Mapping):
            invalid += 1
            errors.append(f"invalid_task_outcome:{task.task_id}")
            continue
        flags: dict[str, bool] = {}
        for key in ("p2f", "timeout"):
            if key not in raw:
                continue
            value = raw[key]
            if not isinstance(value, bool):
                invalid += 1
                errors.append(f"invalid_task_outcome:{task.task_id}:{key}")
                continue
            flags[key] = value
        if flags.get("p2f") is True:
            p2f.append(task.task_id)
        if flags.get("timeout") is True:
            timeout.append(task.task_id)
        if flags.get("p2f") is True and flags.get("timeout") is True:
            both.append(task.task_id)
    affected_ids = sorted(set(affected_ids))
    p2f = sorted(set(p2f))
    timeout = sorted(set(timeout))
    both = sorted(set(both))
    return OutcomeIntersections(
        affected_task_ids=tuple(affected_ids),
        p2f_task_ids=tuple(p2f),
        timeout_task_ids=tuple(timeout),
        p2f_and_timeout_task_ids=tuple(both),
        counts={
            "affected_tasks": len(affected_ids),
            "p2f": len(p2f),
            "timeout": len(timeout),
            "p2f_and_timeout": len(both),
            "invalid_outcomes": invalid,
        },
    )


def _limits(
    session_limits: Mapping[str, Any] | None, session_id: str
) -> tuple[float | None, float | None]:
    if not session_limits:
        return None, None
    raw = session_limits.get(session_id)
    if raw is None:
        return None, None
    if isinstance(raw, Mapping):
        started_raw = raw.get("started_at")
        budget_raw = raw.get("budget_seconds")
    else:
        started_raw = getattr(raw, "started_at", None)
        budget_raw = getattr(raw, "budget_seconds", None)
    started = float(started_raw) if _is_number(started_raw) else None
    budget = (
        float(budget_raw)
        if _is_number(budget_raw) and float(budget_raw) > 0
        else None
    )
    return started, budget


def _is_hard_keep(point: _DecisionPoint) -> bool:
    if point.subtype in HARD_REDUNDANCY_SUBTYPES:
        return True
    if point.subtype in HARD_GUARDRAIL_SUBTYPES:
        return True
    reason = point.reason_code or ""
    return "explicit_user_constraint" in reason or "explicit_constraint" in reason


def _observed_restore_time(
    analysis: _Analysis | None, confirm_time: float | None
) -> float | None:
    if analysis is None or not analysis.same_target or confirm_time is None:
        return None
    times = [
        step.ts
        for step in analysis.window
        if step.target == analysis.anchor_target and step.ts is not None
    ]
    if not times:
        return None
    observed = min(times)
    return observed if observed > confirm_time else None


def _release_time(
    point: _DecisionPoint,
    merged: _MergedDelivery | None,
    index: _StepIndex,
) -> float | None:
    if point.balance_decision != "allow_on_persistence":
        return None
    if point.allow_execution is not True or not _is_text(point.call_id):
        return None
    matches = index.by_call.get((point.session_id, str(point.call_id)), [])
    if len(matches) != 1:
        return None
    step = matches[0]
    if step.ts is None or step.ts < point.decided_at:
        return None
    available = step.ts
    if point.delivery_id is not None:
        if (
            merged is None
            or merged.confirm_time is None
            or merged.contradicted
            or merged.unknown_unstarted
        ):
            return None
        # A late receipt confirmation cannot make a past shadow decision see it.
        available = max(available, merged.confirm_time)
    return available


def _shadow_report(
    points: Sequence[_DecisionPoint],
    merged_by_key: Mapping[tuple[str, str, str], _MergedDelivery],
    analyses: Mapping[tuple[str, str, str], _Analysis],
    index: _StepIndex,
    session_limits: Mapping[str, Any] | None,
    *,
    breaker_threshold: int,
    reminder_threshold: int,
    elapsed_ratio_threshold: float,
    base_cooldown_turns: int,
    errors: list[str],
) -> ShadowReport:
    by_session: dict[str, list[_DecisionPoint]] = {}
    for point in points:
        by_session.setdefault(point.session_id, []).append(point)

    decisions: list[ShadowDecision] = []
    missing_budget: set[str] = set()
    missing_start: set[str] = set()

    for session_id in sorted(by_session):
        session_points = sorted(
            by_session[session_id], key=lambda p: (p.decided_at, p.order)
        )
        ordinals: dict[str, int] = {}
        # (confirm_time, decision_time, subtype, turn_ordinal)
        reminder_facts: list[tuple[float, float, str | None, int]] = []
        # (decision_time, subtype, fact_time)
        persist_facts: list[tuple[float, str | None, float]] = []
        started, budget = _limits(session_limits, session_id)
        if budget is None:
            missing_budget.add(session_id)
        if started is None:
            missing_start.add(session_id)

        for position, point in enumerate(session_points, start=1):
            if point.turn_ordinal is not None:
                current_ordinal = point.turn_ordinal
            else:
                turn_key = point.turn_id or ""
                if turn_key not in ordinals:
                    ordinals[turn_key] = len(ordinals) + 1
                current_ordinal = ordinals[turn_key]
            now = point.decided_at
            elapsed_ratio = (
                max(0.0, (now - started) / budget)
                if started is not None and budget is not None
                else None
            )
            previous_reminders = [
                fact
                for fact in reminder_facts
                if fact[0] < now and fact[1] < now
            ]
            reminders_before = len(previous_reminders)
            persisted_before = sum(
                1
                for fact in persist_facts
                if fact[1] == point.subtype
                and fact[0] < now
                and fact[2] < now
            )
            backoff = reminders_before >= reminder_threshold or (
                elapsed_ratio is not None
                and elapsed_ratio > elapsed_ratio_threshold
            )
            cooldown = (
                base_cooldown_turns * 2 if backoff else base_cooldown_turns
            )
            hard_keep = _is_hard_keep(point)
            suppressed = False
            if point.action in GUIDANCE_ACTIONS and not hard_keep:
                same_subtype = [
                    fact
                    for fact in previous_reminders
                    if fact[2] == point.subtype
                ]
                if same_subtype:
                    last_ordinal = max(fact[3] for fact in same_subtype)
                    if current_ordinal - last_ordinal < cooldown:
                        suppressed = True
            breaker = persisted_before >= breaker_threshold

            shadow_action = point.action
            reasons: list[str] = []
            if breaker and not hard_keep:
                shadow_action = OBSERVE_ACTION
                reasons.append("session_circuit_breaker")
            if (
                backoff
                and point.action in GUIDANCE_ACTIONS
                and not hard_keep
                and point.subtype in LOW_EFFICIENCY_SUBTYPES
            ):
                shadow_action = OBSERVE_ACTION
                reasons.append("pause_low_efficiency_guidance")
            if suppressed:
                shadow_action = OBSERVE_ACTION
                reasons.append("cooldown_turns")

            decisions.append(
                ShadowDecision(
                    delivery_id=point.delivery_id,
                    session_id=session_id,
                    decision_index=position,
                    decided_at=now,
                    subtype=point.subtype,
                    original_action=point.action,
                    shadow_action=shadow_action,
                    breaker_triggered=breaker,
                    backoff_triggered=backoff,
                    shadow_cooldown_turns=cooldown,
                    elapsed_ratio=elapsed_ratio,
                    reminders_before=reminders_before,
                    subtype_persisted_before=persisted_before,
                    hard_guardrail_retained=hard_keep,
                    suppressed_by_cooldown=suppressed,
                    reasons=tuple(reasons),
                )
            )

            merged = (
                merged_by_key.get(point.delivery_key)
                if point.delivery_key is not None
                else None
            )
            confirmed = (
                merged is not None
                and merged.receipts == set(RECEIPT_STAGES)
                and not merged.contradicted
                and not merged.unknown_unstarted
                and merged.confirm_time is not None
            )
            confirm_time = merged.confirm_time if confirmed else None
            valid_block = (
                confirmed
                and merged is not None
                and merged.allow_execution is not True
                and merged.non_execution_proven is True
            )
            analysis = (
                analyses.get(point.delivery_key)
                if point.delivery_key is not None
                else None
            )
            if point.action in GUIDANCE_ACTIONS and confirmed:
                reminder_facts.append(
                    (confirm_time, now, point.subtype, current_ordinal)
                )
                ignore_time = _observed_restore_time(analysis, confirm_time)
                if ignore_time is not None:
                    persist_facts.append((now, point.subtype, ignore_time))
            if point.action in BLOCKING_ACTIONS:
                restore_time = _observed_restore_time(
                    analysis, confirm_time if valid_block else None
                )
                if restore_time is None:
                    restore_time = _release_time(point, merged, index)
                if restore_time is not None:
                    persist_facts.append((now, point.subtype, restore_time))

    return ShadowReport(
        decisions=tuple(decisions),
        missing_budget_sessions=tuple(sorted(missing_budget)),
        missing_start_sessions=tuple(sorted(missing_start)),
    )


def compute_intervention_telemetry(
    audit_rows: Sequence[Any],
    tool_steps: Sequence[Any],
    *,
    task_outcomes: Mapping[str, Any] | None = None,
    session_limits: Mapping[str, Any] | None = None,
    window_steps: int = 3,
    breaker_threshold: int = 2,
    reminder_threshold: int = 4,
    elapsed_ratio_threshold: float = 0.7,
    base_cooldown_turns: int = 2,
) -> TelemetryReport:
    """Compute C7 rates, denominators, affected tasks, post-hoc joins and V3 shadow."""

    errors: list[str] = []
    counts: dict[str, int] = {}
    deliveries, points = _merge_audit(audit_rows, errors, counts)
    index = _build_step_index(tool_steps, errors, counts)

    all_evaluations: list[DeliveryEvaluation] = []
    analyses: dict[tuple[str, str, str], _Analysis] = {}
    for merged in deliveries:
        evaluation, analysis = _evaluate_delivery(
            merged, index, window_steps, counts
        )
        all_evaluations.append(evaluation)
        if analysis is not None:
            analyses[merged.key] = analysis

    blocking = [ev for ev in all_evaluations if ev.family == "block"]
    guidance = [ev for ev in all_evaluations if ev.family == "guidance"]
    shared_technical = sum(
        1 for ev in all_evaluations if ev.family == "unknown"
    )
    retry_bypass = _metric("block", blocking, shared_technical)
    loop_break = _metric("guidance", guidance, shared_technical)

    affected = _affected_tasks(all_evaluations)
    posthoc = _posthoc_intersections(affected, task_outcomes, errors)
    merged_by_key = {merged.key: merged for merged in deliveries}
    shadow = _shadow_report(
        points,
        merged_by_key,
        analyses,
        index,
        session_limits,
        breaker_threshold=breaker_threshold,
        reminder_threshold=reminder_threshold,
        elapsed_ratio_threshold=elapsed_ratio_threshold,
        base_cooldown_turns=base_cooldown_turns,
        errors=errors,
    )
    return TelemetryReport(
        retry_bypass=retry_bypass,
        loop_break=loop_break,
        denominators_retry_bypass=dict(retry_bypass.denominators),
        denominators_loop_break=dict(loop_break.denominators),
        affected_tasks=affected,
        posthoc_intersections=posthoc,
        shadow=shadow,
        audit_field_gaps=AUDIT_FIELD_GAPS,
        missing_field_counts=counts,
        errors=tuple(errors),
    )
