"""Intervention API (CUR-INTERVENE).

Records cleanup plans and execution results.  POST accepts multiple action
types (cleanup, cleanup_plan, cleanup_execute, terminate_process, inject_prompt,
hook_block); GET lists recorded interventions.  ``cleanup_execute`` can run the
harness executor when concrete span ids are provided; other actions remain
record-only.

The ``action`` field has been extended (Task 5) to support the full cleanup
lifecycle while remaining backward-compatible with ``"cleanup"``.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict

from fastapi import APIRouter, Depends, HTTPException, Request
from sqlalchemy.orm import Session as DBSession

from src.engine.agent_adapters.hermes import HermesAdapterError
from src.engine.agent_adapters.intervention_target_store import (
    InterventionTargetStoreError,
)
from src.engine.agent_adapters.openclaw import OpenClawAdapterError
from src.engine.collection.monitoring.process_sampler import PsutilAdapter
from src.engine.diagnosis.policies import RuntimePolicy, is_valid_level
from src.engine.platform.schemas.intervention import (
    CleanupRecord,
    InterventionCreate,
    InterventionSummary,
)
from src.engine.platform.storage.database import get_db
from src.engine.platform.storage.models import (
    BehaviorNodeRecord,
    Finding,
    Intervention,
    OtelSpan,
    RedundancyFindingRecord,
    Session,
    Suggestion,
)
from src.engine.platform.storage.repositories.settings import (
    get_monitoring_settings,
)
from src.harness.executor import CleanupConfirmation, execute_cleanup_plan
from src.harness.process_controller import OsProcessAdapter, ProcessController
from src.harness.profile.session_profile import build_session_redundancy_profile
from src.harness.skills.cleanup_redundant_spans import CleanupAction, CleanupPlan
from src.harness.span_pid_resolver import SpanPidResolver

router = APIRouter()

# Stable IDs for system placeholder records that anchor cleanup interventions.
_SYSTEM_SESSION_ID = "_system"
_SYSTEM_FINDING_ID = "_system_cleanup_finding"
_SYSTEM_SUGGESTION_ID = "_system_cleanup_suggestion"


def _ensure_system_records(db: DBSession) -> str:
    """Ensure placeholder system records exist for cleanup interventions.

    Intervention → Suggestion → Finding → Session is the FK chain.
    This creates minimal placeholder records if they don't already exist.

    Returns:
        The suggestion id to use for cleanup interventions.
    """
    # Session
    if not db.query(Session).filter(Session.id == _SYSTEM_SESSION_ID).first():
        db.add(
            Session(
                id=_SYSTEM_SESSION_ID,
                source_kind="system",
                status="system",
            )
        )

    # Finding
    if not db.query(Finding).filter(Finding.id == _SYSTEM_FINDING_ID).first():
        db.add(
            Finding(
                id=_SYSTEM_FINDING_ID,
                session_id=_SYSTEM_SESSION_ID,
                finding_type="cleanup",
                title="System cleanup intervention placeholder",
                description="Auto-generated placeholder for cleanup intervention records.",
                confidence=1.0,
            )
        )

    # Suggestion
    if not db.query(Suggestion).filter(Suggestion.id == _SYSTEM_SUGGESTION_ID).first():
        db.add(
            Suggestion(
                id=_SYSTEM_SUGGESTION_ID,
                finding_id=_SYSTEM_FINDING_ID,
                suggestion_type="cleanup",
                title="Cleanup redundant spans",
                description="One-click cleanup of redundant or high-resource spans.",
            )
        )

    db.commit()
    return _SYSTEM_SUGGESTION_ID


_DEFAULT_HOOK_BLOCK_REASON = "用户确认中止重复动作"


def _resolve_hook_block_target(entity_keys) -> tuple[str | None, str | None]:
    """Re-derive (tool, target) from a behavior node's entity_keys.

    ``target`` is the same private identity the box plugin computes for the
    tool call (e.g. ``artifact:pptx:...``), so a later call to the same
    artifact matches it.  Bash-style command identities are out of scope.
    """
    keys = entity_keys if isinstance(entity_keys, dict) else {}
    tool = keys.get("tool_name")
    target = (
        keys.get("semantic_target")
        or keys.get("file_path")
        or keys.get("action_command")
    )
    tool = tool if isinstance(tool, str) and tool.strip() else None
    target = target if isinstance(target, str) and target.strip() else None
    return tool, target


def _record_structured_hook_block(
    db: DBSession,
    body: InterventionCreate,
    *,
    adapter: object,
    unconfigured_code: str,
    failed_code: str,
) -> dict:
    """One structured manual path shared by explicit agent routes.

    Every selected finding goes through the resolved adapter's
    ``record_manual_selection`` (shared planner + Store, ``source=manual``).
    A missing adapter is a 503 under *unconfigured_code*, never a fall back
    to the legacy target JSON; a contract or Store conflict fails as a coded
    422 *before* any audit row exists.  Only Store success produces the
    result dict, and it records only where the decision lives — it is never
    a gate input.
    """
    session_id = (body.session_id or "").strip()
    if adapter is None:
        raise HTTPException(
            status_code=503,
            detail={
                "code": unconfigured_code,
                "detail": "no adapter is configured on this route",
            },
        )
    finding_ids = tuple(dict.fromkeys(body.finding_ids or ()))
    try:
        receipts = adapter.record_manual_selection(db, session_id, finding_ids)
    except (
        HermesAdapterError,
        OpenClawAdapterError,
        InterventionTargetStoreError,
    ) as exc:
        db.rollback()
        raise HTTPException(
            status_code=422,
            detail={
                "code": getattr(exc, "code", failed_code),
                "detail": str(exc),
            },
        ) from exc
    return {
        "action": "hook_block",
        "session_id": session_id,
        "storage": "intervention_targets",
        "finding_ids": list(finding_ids),
        "target_record_ids": [
            receipt.external_receipt_id for receipt in receipts
        ],
    }


def _build_hook_block_result(db: DBSession, body: InterventionCreate) -> dict:
    """Record a hook_block by re-deriving (tool, target) from findings.

    The client sends only ``session_id`` + ``finding_ids``; block targets are
    resolved here from the stored redundancy findings, never from a
    client-supplied target.  Only structural findings with a resolvable
    target are recorded; others are silently skipped.  A finding id that does
    not belong to the session is rejected.

    Every confirmed finding gets its own entry, including several findings
    that share one target: the gate collects targets into a set, so repeats
    cost nothing there, while dropping them here would leave those findings
    off the confirmed list and stuck in the orb forever.
    """
    session_id = (body.session_id or "").strip()
    if not session_id or not body.finding_ids:
        raise HTTPException(
            status_code=422,
            detail="hook_block requires session_id and finding_ids",
        )
    finding_ids = list(dict.fromkeys(body.finding_ids))
    records = (
        db.query(RedundancyFindingRecord)
        .filter(
            RedundancyFindingRecord.session_id == session_id,
            RedundancyFindingRecord.id.in_(finding_ids),
        )
        .all()
    )
    by_id = {record.id: record for record in records}
    if len(by_id) != len(finding_ids):
        raise HTTPException(
            status_code=422,
            detail="Every finding must belong to the requested session",
        )
    nodes = {
        node.node_id: node
        for node in db.query(BehaviorNodeRecord)
        .filter(
            BehaviorNodeRecord.session_id == session_id,
            BehaviorNodeRecord.node_id.in_(
                [record.node_id for record in records]
            ),
        )
        .all()
    }
    # 拦截必须和劝导用同一把尺子：劝导层（注入）建画像时会用 gate_all 把
    # 「不该提约束」的靶子丢掉（例如对一次写操作说"别写了"，而用户恰恰要求写）。
    # 闸门以前不看这一层，于是出现过「劝导层拒绝劝、闸门却硬拦」，模型以为工具
    # 坏了、放弃交付物。现在只记录过闸活下来的靶子。
    try:
        profile = build_session_redundancy_profile(
            db, session_id, selected_finding_ids=finding_ids, word_warnings=False
        )
        allowed_targets = {entry.target for entry in profile.forbidden_targets}
    except Exception:  # noqa: BLE001
        allowed_targets = None   # 建画像失败就不过滤，保持原行为（不静默变严）
    reason = (body.reason or "").strip() or _DEFAULT_HOOK_BLOCK_REASON
    targets: list[dict] = []
    for finding_id in finding_ids:
        record = by_id[finding_id]
        if (record.decided_by or "") != "structural":
            continue
        node = nodes.get(record.node_id)
        tool, target = _resolve_hook_block_target(
            node.entity_keys if node is not None else None
        )
        if tool is None or target is None:
            continue
        if allowed_targets is not None and target not in allowed_targets:
            continue
        targets.append(
            {
                "tool": tool,
                "target": target,
                "finding_id": finding_id,
                "category": record.category,
            }
        )
    return {
        "action": "hook_block",
        "session_id": session_id,
        "reason": reason,
        "targets": targets,
        "span_ids": [],
        "node_labels": [],
        "pattern_id": "",
    }


def _build_result(body: InterventionCreate) -> dict:
    """Build the result dict based on the action type.

    All result dicts include ``span_ids``, ``node_labels``, ``pattern_id``,
    and ``action``.  Action-specific fields are added for execution results.
    """
    base = {
        "span_ids": body.span_ids,
        "node_labels": body.node_labels,
        "pattern_id": body.pattern_id,
        "action": body.action,
    }

    if body.action == "cleanup_execute":
        # Use real executor results from the request body when provided;
        # fall back to span_ids as targets when no detailed results are given.
        base["targets"] = body.targets or [
            {"target_id": sid, "mode": "cancel"} for sid in body.span_ids
        ]
        base["results"] = body.results or [
            {"target_id": sid, "status": "planned", "actual_mode": "cancel"}
            for sid in body.span_ids
        ]
        base["requires_secondary_confirmation"] = (
            [] if not body.requires_secondary_confirmation
            else [sid for sid in body.span_ids]
        )

    if body.note:
        base["note"] = body.note

    return base


def _extract_root_pid(resource_attributes: dict | None) -> int | None:
    """Return the root process pid from OTel resource attributes, if present."""
    if not resource_attributes:
        return None
    for key in ("process.pid", "resource.process.pid", "os.process.pid"):
        raw = resource_attributes.get(key)
        if raw is None:
            continue
        try:
            pid = int(raw)
        except (TypeError, ValueError):
            continue
        if pid > 0:
            return pid
    return None


def _find_session_id_for_spans(db: DBSession, span_ids: list[str]) -> str:
    """Find the session id for the first known span in *span_ids*."""
    if not span_ids:
        return ""
    row = (
        db.query(OtelSpan)
        .filter(OtelSpan.span_id.in_(span_ids))
        .order_by(OtelSpan.start_time_unix_nano.asc().nullslast())
        .first()
    )
    return row.session_id if row and row.session_id else ""


def _find_root_pid_for_session(db: DBSession, session_id: str) -> int | None:
    """Best-effort root PID lookup from OTel resource attributes."""
    if not session_id:
        return None
    rows = (
        db.query(OtelSpan)
        .filter(OtelSpan.session_id == session_id)
        .order_by(OtelSpan.start_time_unix_nano.asc().nullslast())
        .all()
    )
    for row in rows:
        pid = _extract_root_pid(row.resource_attributes_json)
        if pid is not None:
            return pid
    return None


def _target_to_dict(target) -> dict:
    data = asdict(target)
    data["mode"] = data.get("requested_mode")
    return data


def _result_to_dict(result) -> dict:
    data = asdict(result)
    data["target"] = _target_to_dict(result.target)
    data["target_id"] = result.target.target_id
    data["span_id"] = result.target.span_id
    data["pid_tree"] = list(result.target.pid_tree)
    return data


def _build_not_executable_result(body: InterventionCreate, reason: str) -> dict:
    base = _build_result(
        body.model_copy(
            update={
                "targets": [
                    {"target_id": sid, "mode": "not_executable"}
                    for sid in body.span_ids
                ],
                "results": [
                    {
                        "target_id": sid,
                        "status": "not_executable",
                        "actual_mode": "not_executable",
                        "message": reason,
                    }
                    for sid in body.span_ids
                ],
            }
        )
    )
    return base


def _build_result_with_execution(
    body: InterventionCreate,
    *,
    db: DBSession,
    process_controller: ProcessController | None = None,
    span_pid_resolver=None,
    monitor=None,
    confirmed: bool | None = None,
    secondary_confirmed: bool | None = None,
) -> dict:
    """Build result for cleanup_execute, running executor when needed."""
    if body.action != "cleanup_execute" or body.targets is not None or body.results is not None:
        return _build_result(body)

    if not body.span_ids:
        return _build_result(body)

    session_id = _find_session_id_for_spans(db, body.span_ids)
    if not session_id:
        return _build_not_executable_result(
            body, "No OTel span found for requested cleanup_execute span_ids."
        )

    actions = [
        CleanupAction(
            target=span_id,
            pattern_id=body.pattern_id or "interventions:cleanup_execute",
            reason=body.note or "User requested one-click cleanup execution.",
            severity="high",
            source_verdict="confirmed_redundant",
        )
        for span_id in body.span_ids
    ]
    plan = CleanupPlan(
        session_id=session_id,
        actions=actions,
        total_actions=len(actions),
        requires_confirmation=True,
    )

    if process_controller is None:
        process_controller = ProcessController(
            adapter=OsProcessAdapter(),
            timeout=1.0,
        )
    if span_pid_resolver is None:
        resolver = SpanPidResolver(
            db=db,
            os_adapter=PsutilAdapter(),
            monitor=monitor,
            root_pid=_find_root_pid_for_session(db, session_id),
        )
        span_pid_resolver = resolver.resolve

    extras = getattr(body, "model_extra", None) or {}

    def optional_confirmation(name: str, supplied: bool | None) -> bool | None:
        if isinstance(supplied, bool):
            return supplied
        direct = getattr(body, name, None)
        if isinstance(direct, bool):
            return direct
        extra = extras.get(name) if isinstance(extras, dict) else None
        return extra if isinstance(extra, bool) else None

    confirmed_value = optional_confirmation("confirmed", confirmed)
    secondary_value = optional_confirmation(
        "secondary_confirmed", secondary_confirmed
    )
    settings = get_monitoring_settings(db)
    configured_level = (
        getattr(settings, "intervention_level", None)
        if settings is not None
        else None
    )
    level = (
        configured_level
        if isinstance(configured_level, str) and is_valid_level(configured_level)
        else "L1"
    )

    summary = execute_cleanup_plan(
        plan,
        confirmation=CleanupConfirmation(
            confirmed=True if confirmed_value is None else confirmed_value,
            secondary_confirmed=(
                False if secondary_value is None else secondary_value
            ),
        ),
        runtime_policy=RuntimePolicy(level=level),
        process_controller=process_controller,
        span_pid_resolver=span_pid_resolver,
    )

    executed_body = body.model_copy(
        update={
            "targets": [_target_to_dict(target) for target in summary.targets],
            "results": [_result_to_dict(result) for result in summary.results],
            "requires_secondary_confirmation": (
                level == "L4" and bool(summary.requires_secondary_confirmation)
            ),
        }
    )
    return _build_result(executed_body)


@router.post("", response_model=InterventionSummary, status_code=201)
async def create_intervention(
    request: Request,
    body: InterventionCreate,
    db: DBSession = Depends(get_db),
):
    """Record a cleanup intervention.

    Writes an :class:`Intervention` row with a consistent JSON ``result``
    field containing ``span_ids``, ``node_labels``, ``pattern_id``, and
    ``action``.  ``cleanup_execute`` runs the real executor before recording
    results; all other actions are record-only.

    Accepted actions: ``cleanup``, ``cleanup_plan``, ``cleanup_execute``,
    ``terminate_process``, ``inject_prompt``, ``hook_block``.

    **P2 fix:** ``span_ids`` entries are validated to reject pattern labels
    (e.g. ``"[tool_decision:Grep]"``) that belong in ``node_labels``.
    """
    _validate_span_ids(body.span_ids)
    suggestion_id = _ensure_system_records(db)

    if body.action == "cleanup_execute":
        confirmed: bool | None = None
        secondary_confirmed: bool | None = None
        try:
            raw_body = await request.json()
        except Exception:  # noqa: BLE001 - malformed/consumed JSON means omitted
            raw_body = None
        if isinstance(raw_body, dict):
            raw_confirmed = raw_body.get("confirmed")
            if isinstance(raw_confirmed, bool):
                confirmed = raw_confirmed
            raw_secondary = raw_body.get("secondary_confirmed")
            if isinstance(raw_secondary, bool):
                secondary_confirmed = raw_secondary
        result = _build_result_with_execution(
            body,
            db=db,
            monitor=getattr(request.app.state, "session_resource_monitor", None),
            confirmed=confirmed,
            secondary_confirmed=secondary_confirmed,
        )
    elif body.action == "hook_block":
        # Only the session's own agent facts route to a structured adapter
        # path — an explicit three-way dispatch, never source_kind or class
        # detection; every other hook_block keeps its legacy audit behavior.
        requested_session = db.get(Session, (body.session_id or "").strip())
        identity = (
            (
                getattr(requested_session, "agent_kind", None),
                getattr(requested_session, "ingress_kind", None),
            )
            if requested_session is not None
            else (None, None)
        )
        if identity == ("hermes", "direct"):
            result = _record_structured_hook_block(
                db,
                body,
                adapter=getattr(request.app.state, "hermes_adapter", None),
                unconfigured_code="HERMES_ROUTE_UNCONFIGURED",
                failed_code="HERMES_HOOK_BLOCK_FAILED",
            )
        elif identity == ("openclaw", "otel"):
            result = _record_structured_hook_block(
                db,
                body,
                adapter=getattr(request.app.state, "openclaw_adapter", None),
                unconfigured_code="OPENCLAW_ROUTE_UNCONFIGURED",
                failed_code="OPENCLAW_HOOK_BLOCK_FAILED",
            )
        else:
            result = _build_hook_block_result(db, body)
    else:
        result = _build_result(body)

    intervention = Intervention(
        suggestion_id=suggestion_id,
        action=body.action,
        actor="user",
        result=json.dumps(result, ensure_ascii=False),
    )
    db.add(intervention)
    db.commit()
    db.refresh(intervention)

    return InterventionSummary(
        id=intervention.id,
        action=intervention.action,
        actor=intervention.actor,
        created_at=intervention.created_at,
        result=result,
    )


@router.get("", response_model=list[InterventionSummary])
async def list_interventions(
    db: DBSession = Depends(get_db),
):
    """List recorded interventions, most recent first (capped at 100)."""
    rows = (
        db.query(Intervention)
        .order_by(Intervention.created_at.desc())
        .limit(100)
        .all()
    )
    return [
        InterventionSummary(
            id=r.id,
            action=r.action,
            actor=r.actor,
            created_at=r.created_at,
            result=_parse_result_json(r.result),
        )
        for r in rows
    ]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _parse_result_json(raw: str | None) -> dict | None:
    """Parse the ``result`` column back to a dict, or None on failure."""
    if not raw:
        return None
    try:
        return json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        return None


# P2 fix: pattern-label regex — catches entries like "[tool_decision:Grep]"
# or "[tool_decision:Grep × 3]" that belong in node_labels, not span_ids.
_PATTERN_LABEL_RE = re.compile(r"^\[.+\]$")


def _validate_span_ids(span_ids: list[str]) -> None:
    """Reject span_ids that look like KB pattern labels (P2 fix).

    Pattern labels (e.g. ``"[tool_decision:Grep]"``) are bracket-wrapped
    kind:detail strings that belong in ``node_labels``, not ``span_ids``.
    Real span ids are opaque identifiers — we do NOT enforce hex-only to
    avoid breaking non-standard id formats.

    Returns ``None`` on success; raises :class:`HTTPException` (422) on
    the first invalid entry.
    """
    for i, sid in enumerate(span_ids):
        if not sid.strip():
            raise HTTPException(
                status_code=422,
                detail=f"span_ids[{i}] is empty. Provide a real span id or omit it.",
            )
        if _PATTERN_LABEL_RE.match(sid):
            raise HTTPException(
                status_code=422,
                detail=(
                    f"span_ids[{i}]={sid!r} looks like a KB pattern label "
                    f"(contains brackets). Pattern labels belong in "
                    f"node_labels, not span_ids."
                ),
            )


# ---------------------------------------------------------------------------
# Cleanup records
# ---------------------------------------------------------------------------


# "tool_gate_block" is written by hermes_bridge.py straight past the
# InterventionAction Literal, so it must stay a string literal here too.
_CLEANUP_RECORD_ACTIONS = ("hook_block", "tool_gate_block")


def _session_payloads(db: DBSession, session_id: str) -> list[tuple[Intervention, dict]]:
    """Rows of either cleanup action that name this session, oldest first.

    ``interventions`` has no session column, so the session lives inside the
    ``result`` JSON and the filter has to happen in Python.  Malformed rows
    are skipped rather than failing the whole listing.
    """
    rows = (
        db.query(Intervention)
        .filter(Intervention.action.in_(_CLEANUP_RECORD_ACTIONS))
        .order_by(Intervention.created_at.asc())
        .all()
    )
    matched: list[tuple[Intervention, dict]] = []
    for row in rows:
        payload = _parse_result_json(row.result)
        if not isinstance(payload, dict):
            continue
        if payload.get("session_id") != session_id:
            continue
        matched.append((row, payload))
    return matched


@router.get("/cleanup-records", response_model=list[CleanupRecord])
async def list_cleanup_records(
    session_id: str,
    db: DBSession = Depends(get_db),
):
    """What this box session has had cleaned up, newest confirmation first.

    One entry per blocked target: the same target confirmed many times is one
    cleanup to the user, and the gate matches on target alone anyway.
    ``confirmed_at`` is the first time it was confirmed; ``blocked_count`` is
    how many tool calls the gate has turned away on it since.
    """
    session_id = (session_id or "").strip()
    if not session_id:
        raise HTTPException(status_code=422, detail="session_id is required")

    records: dict[str, CleanupRecord] = {}
    blocked: dict[str, int] = {}
    for row, payload in _session_payloads(db, session_id):
        if payload.get("action") == "tool_gate_block":
            target = payload.get("target")
            if isinstance(target, str) and target:
                blocked[target] = blocked.get(target, 0) + 1
            continue
        for entry in payload.get("targets") or []:
            if not isinstance(entry, dict):
                continue
            target = entry.get("target")
            tool = entry.get("tool")
            if not isinstance(target, str) or not target:
                continue
            if not isinstance(tool, str) or not tool:
                continue
            if target in records:
                continue
            category = entry.get("category")
            records[target] = CleanupRecord(
                target=target,
                tool=tool,
                category=category if isinstance(category, str) else None,
                confirmed_at=row.created_at,
            )
    for target, count in blocked.items():
        if target in records:
            records[target].blocked_count = count

    ordered = sorted(
        records.values(),
        key=lambda record: (record.confirmed_at is not None, record.confirmed_at),
        reverse=True,
    )
    return ordered
