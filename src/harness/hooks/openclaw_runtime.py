"""OpenClaw hook runtime: host event in, shared evaluator, host reply out.

No redundancy rule and no wording lives here.  One OpenClaw tool call,
already normalized by ``openclaw_tools``, becomes the same :class:`HookInput`
the Claude modern hook builds for Bash (``tool_name="Bash"``,
``target_path=<shared action identity>``); the strict ForbiddenSet comes
from the shared ``build_plan_forbidden_set``; the decision comes from the
shared ``evaluate_next_tool_call`` over a :class:`SessionLedger`.  Only the
reply is translated into the host's shape, with the evaluator's text passed
through verbatim:

- allow -> no reply;
- deny -> ``{"block": True, "blockReason": reason}``;
- ask -> ``{"requireApproval": ...}`` for this call only (allow-once/deny),
  the same reason as title and description;
- annotate -> no block, and ``"\\n".join(annotations) or reason`` handed back
  as context text for the host's context entry.

An input the shared matcher cannot prove (``unsupported``) is never
evaluated and never blocked.  The ledger is rebuilt from the database on
every evaluation: only calls registered for the session at or after the
activation time, whose before proves a shared identity and whose after
succeeded, count as completed -- in host order within their registration
order -- so re-delivered or re-played events are applied once, and failed or
result-less calls never become repeat evidence.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Literal

from sqlalchemy.orm import Session as DbSession

from src.engine.agent_adapters.openclaw_tool_evidence import OpenClawToolEvidenceRecorder
from src.engine.agent_adapters.openclaw_tools import OpenClawToolInput
from src.engine.diagnosis.policies import RuntimePolicy
from src.engine.platform.storage.models import OpenClawActionCorrelationRecord
from src.harness.hooks.context_emitter import _DEFAULT_MAX_CHARS, emit_context
from src.harness.hooks.pattern_hook import HookInput, SessionLedger, evaluate_next_tool_call
from src.harness.hooks.plan_forbidden import build_plan_forbidden_set

GateDecision = Literal["allow", "deny", "ask", "annotate", "unsupported"]


@dataclass(frozen=True)
class OpenClawGateResult:
    decision: GateDecision
    host_reply: dict | None = None
    context_text: str | None = None
    reason_code: str | None = None
    reason_path: str = "none"
    kind: str | None = None


def _naive(value: datetime) -> datetime:
    return value.replace(tzinfo=None) if value.tzinfo is not None else value


def rebuild_ledger(db: DbSession, session_id: str, *, activated_at: datetime) -> SessionLedger:
    """The session ledger from verified successful calls since activation."""
    records = (
        db.query(OpenClawActionCorrelationRecord)
        .filter(
            OpenClawActionCorrelationRecord.session_id == session_id,
            OpenClawActionCorrelationRecord.state.in_(("pending", "bound")),
        )
        .all()
    )
    completed: list[tuple[datetime, int, str]] = []
    for record in records:
        if record.registered_at is None or _naive(record.registered_at) < _naive(activated_at):
            continue
        evidence = record.tool_evidence_json
        identity = OpenClawToolEvidenceRecorder.strong_identity(evidence)
        after = (evidence or {}).get("after") or {}
        if identity is None or after.get("outcome") != "succeeded":
            continue
        completed.append((_naive(record.registered_at), int(after.get("host_sequence") or 0),
                          identity))
    ledger = SessionLedger()
    for _registered, _sequence, identity in sorted(completed):
        ledger.record_completed_call("Bash", identity)
    return ledger


def evaluate_openclaw_call(
    normalized: OpenClawToolInput,
    *,
    session_id: str,
    plans,
    confirmed,
    level: str,
    ledger: SessionLedger,
) -> OpenClawGateResult:
    """Evaluate one normalized call with the shared evaluator."""
    if normalized.status != "supported" or not normalized.action_identity:
        return OpenClawGateResult(decision="unsupported", reason_code=normalized.reason_code)
    forbidden_set = build_plan_forbidden_set(
        plans, confirmed, category_unmapped_code="OPENCLAW_HOOK_CATEGORY_UNMAPPED"
    )
    out = evaluate_next_tool_call(
        HookInput(
            event="PreToolUse",
            tool_name=normalized.tool_name,
            target_path=normalized.action_identity,
            session_id=session_id,
        ),
        runtime_policy=RuntimePolicy(level=level),  # type: ignore[arg-type]
        forbidden_set=forbidden_set,
        ledger=ledger,
    )
    common = {"reason_path": out.reason_path, "kind": out.kind}
    if out.decision == "deny":
        return OpenClawGateResult(
            decision="deny", host_reply={"block": True, "blockReason": out.reason}, **common
        )
    if out.decision == "ask":
        return OpenClawGateResult(
            decision="ask",
            host_reply={
                "requireApproval": {
                    "title": out.reason,
                    "description": out.reason,
                    "allowedDecisions": ["allow-once", "deny"],
                }
            },
            **common,
        )
    if out.decision == "annotate":
        return OpenClawGateResult(
            decision="annotate", context_text="\n".join(out.annotations) or out.reason, **common
        )
    return OpenClawGateResult(decision="allow", **common)


class OpenClawFollowup:
    """Balance stages 2/3 on OpenClaw, through the shared followup coordinator.

    Observe only: no OpenClaw path delivers a supplement.  :meth:`start`
    binds the session (the operator's activation stands in for a session
    start), :meth:`user_turn` is the host's run boundary for one user
    message.  A deny the gate answered is kept by :meth:`gate_denied` and
    counts as a written intervention only once the host's after event
    reports the call blocked (the pinned host fires after_tool_call even for
    blocked calls, but its error keeps only the reason's first line).
    Outcomes are the tool-evidence recorder's own
    (``succeeded``/``failed``/``blocked``/``unknown``); an unknown outcome,
    or a block the gate did not answer, has no decodable result.
    """

    def __init__(self, coordinator) -> None:
        if getattr(coordinator, "mode", None) != "observe":
            raise ValueError("OpenClaw followup is observe-only")
        self._coordinator = coordinator

    def start(self, host_session_id: str) -> None:
        self._coordinator.session_start(host_session_id, "startup")

    def user_turn(self, host_session_id: str) -> None:
        self._coordinator.user_prompt(host_session_id)

    def gate_denied(self, host_session_id: str, tool_call_id: str, block_reason: str) -> None:
        self._coordinator.note_gate_deny(host_session_id, tool_call_id, block_reason)

    def before(
        self,
        host_session_id: str,
        tool_call_id: str,
        normalized: OpenClawToolInput,
        *,
        workspace_dir: str | None,
    ) -> None:
        self._coordinator.observe_pre(
            host_session_id,
            tool_call_id,
            normalized.tool_name or "",
            normalized.command,
            workspace_dir,
        )

    def after(
        self,
        host_session_id: str,
        tool_call_id: str,
        normalized: OpenClawToolInput,
        *,
        workspace_dir: str | None,
        outcome: str,
    ) -> None:
        del workspace_dir  # the before event's cwd is the call's
        tool_name = normalized.tool_name or ""
        if outcome == "blocked" and self._coordinator.finish_gate_block(
            host_session_id, tool_call_id, tool_name
        ) is not None:
            return
        self._coordinator.observe_post(
            host_session_id,
            tool_call_id,
            tool_name,
            failed=outcome == "failed",
            # A block the gate did not answer, or no decodable result: neither
            # is a real failure, and both leave the verdict unknown.
            interrupted=outcome not in ("succeeded", "failed"),
        )


def _context_state_path(session_id: str) -> Path:
    """Per-host, per-session throttle state, apart from the Claude route's."""
    data_dir = os.environ.get("TOKEN_TOOL_DATA_DIR")
    base = Path(data_dir) if data_dir else Path.home() / ".tokreduce"
    name = hashlib.sha256(session_id.encode("utf-8")).hexdigest()
    return base / "context-hook-state" / "openclaw" / f"{name}.json"


def emit_openclaw_context(session_id: str, text: str) -> str | None:
    """Emit *text* through the shared ``emit_context`` for one prompt build.

    Truncation and the once-per-text throttle are the Claude route's own;
    the returned value is its ``additionalContext`` verbatim, or ``None``
    when nothing is emitted (blank or already emitted text).
    """
    event = json.dumps({"hook_event_name": "before_prompt_build", "session_id": session_id})
    output = emit_context(
        event,
        text,
        state_path=_context_state_path(session_id),
        max_chars=_DEFAULT_MAX_CHARS,
        audit_log=None,
    )
    return output.get("hookSpecificOutput", {}).get("additionalContext")


__all__ = [
    "OpenClawFollowup",
    "OpenClawGateResult",
    "emit_openclaw_context",
    "evaluate_openclaw_call",
    "rebuild_ledger",
]
