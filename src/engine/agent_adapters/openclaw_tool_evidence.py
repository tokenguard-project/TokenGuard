"""Verified OpenClaw tool evidence on the correlation ledger.

The plugin forwards each ``before_tool_call`` and ``after_tool_call`` of a
registered call.  This module keeps, in the call's correlation row
(``tool_evidence_json``), only what the shared core can use:

- before: the host tool name, host order and the normalized input from
  ``openclaw_tools`` (Bash command + shared action identity, or an explicit
  unsupported reason with its supported evidence fields);
- after: the host status, exit code and duration, an outcome
  (``succeeded`` only for a completed exit-0 run without an error;
  ``blocked``; ``failed``; ``unknown``), and the output cut to the same
  bounded, line-complete excerpt the graph builder uses.

Evidence is keyed by (session, call, phase): a re-delivery is judged on
content -- the host sequence never enters that comparison and the first
recorded sequence is kept --, different content for a recorded phase is a
conflict, and an after whose normalized identity differs from its before
is refused.  An after that arrives first is kept, but only a recorded
before makes the call's identity strong evidence.  The call must be
registered for the same session and not
be terminal.  While the correlation is still pending, each newly recorded
phase sets its deadline: a before without its after means the call is
running, so only the 24-hour hard cap applies; once the after is in, the
5-minute binding window runs from that moment.  Nothing here commits.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Callable, Literal

from sqlalchemy.orm import Session as DbSession

from src.engine.agent_adapters.openclaw_correlation_policy import (
    CORRELATION_IN_FLIGHT_MAX_SECONDS,
    CORRELATION_TTL_SECONDS,
)
from src.engine.agent_adapters.openclaw_tools import normalize_openclaw_tool_call
from src.engine.modeling.graph.builder import _tool_result_excerpt, _tool_result_hash
from src.engine.platform.storage.models import OpenClawActionCorrelationRecord

EVIDENCE_SCHEMA = "openclaw-tool-evidence-v1"


class OpenClawToolEvidenceError(ValueError):
    """A tool event violated its identity or consistency contract."""

    code: str

    def __init__(self, code: str, detail: str = "") -> None:
        self.code = code
        super().__init__(code if not detail else f"{code}: {detail}")


@dataclass(frozen=True)
class OpenClawToolEvent:
    """One forwarded host tool event (fields as the host reports them)."""

    session_id: str
    tool_call_id: str
    phase: Literal["before", "after"]
    host_tool_name: str
    params: dict
    host_sequence: int
    workspace_dir: str | None = None
    tool_kind: str | None = None
    tool_input_kind: str | None = None
    status: str | None = None
    exit_code: int | None = None
    duration_ms: float | None = None
    output: str | None = None
    error: str | None = None


@dataclass(frozen=True)
class OpenClawToolEvidenceResult:
    state: str
    recorded: bool
    changed_session_ids: frozenset[str]


def _outcome(event: OpenClawToolEvent) -> str:
    if event.status == "blocked":
        return "blocked"
    if event.status == "completed" and event.exit_code == 0 and not event.error:
        return "succeeded"
    if event.status in {"completed", "error", "failed"} or event.error:
        return "failed"
    return "unknown"


def has_tool_evidence(evidence: dict | None) -> bool:
    """Whether a correlation row carries any recorded tool phase."""
    return bool(evidence) and any(phase in evidence for phase in ("before", "after"))


def _content_without_sequence(payload: dict) -> dict:
    """The phase payload without its wire-order field, for re-delivery checks.

    The host re-issues a new sequence number per attempt, so only content
    may decide whether a re-delivery carries anything new.
    """
    return {key: value for key, value in payload.items() if key != "host_sequence"}


def _default_clock() -> datetime:
    return datetime.now(timezone.utc)


class OpenClawToolEvidenceRecorder:
    """Record and read the evidence of registered OpenClaw calls."""

    def __init__(self, clock: Callable[[], datetime] | None = None) -> None:
        self._clock = clock or _default_clock

    def record(self, db: DbSession, event: OpenClawToolEvent) -> OpenClawToolEvidenceResult:
        if not isinstance(event, OpenClawToolEvent) or event.phase not in ("before", "after"):
            raise OpenClawToolEvidenceError("OPENCLAW_TOOL_EVENT_INVALID", "bad event carrier")
        record = (
            db.query(OpenClawActionCorrelationRecord)
            .filter(OpenClawActionCorrelationRecord.tool_call_id == event.tool_call_id)
            .one_or_none()
        )
        if record is None:
            raise OpenClawToolEvidenceError(
                "OPENCLAW_TOOL_EVENT_CORRELATION_REQUIRED",
                f"call {event.tool_call_id!r} is not registered",
            )
        if record.session_id != event.session_id:
            raise OpenClawToolEvidenceError(
                "OPENCLAW_TOOL_EVENT_SESSION_MISMATCH",
                f"call {event.tool_call_id!r} belongs to another session",
            )
        if record.state not in ("pending", "bound"):
            raise OpenClawToolEvidenceError(
                "OPENCLAW_TOOL_EVENT_CORRELATION_TERMINAL",
                f"call {event.tool_call_id!r} is {record.state} ({record.failure_code})",
            )

        normalized = normalize_openclaw_tool_call(
            event.host_tool_name, event.params, workspace_dir=event.workspace_dir,
            tool_kind=event.tool_kind, tool_input_kind=event.tool_input_kind,
        )
        if event.phase == "before":
            payload = {
                "host_sequence": event.host_sequence,
                "host_tool_name": event.host_tool_name,
                "tool_kind": event.tool_kind,
                "tool_input_kind": event.tool_input_kind,
                "normalized": {
                    "status": normalized.status,
                    "reason_code": normalized.reason_code,
                    "tool_name": normalized.tool_name,
                    "command": normalized.command,
                    "action_identity": normalized.action_identity,
                },
                "evidence": dict(normalized.evidence),
            }
        else:
            excerpt = (
                _tool_result_excerpt({"output": event.output})
                if isinstance(event.output, str) else None
            )
            payload = {
                "host_sequence": event.host_sequence,
                "status": event.status,
                "exit_code": event.exit_code,
                "duration_ms": event.duration_ms,
                "outcome": _outcome(event),
                "action_identity": normalized.action_identity,
                "error_line": event.error.split("\n")[0] if event.error else None,
            }
            if excerpt is not None:
                payload["output_excerpt"] = excerpt[0]
                payload["output_excerpt_truncated"] = "true" if excerpt[1] else "false"
                # The same result digest the graph builder computes for a log body.
                payload["result_hash"] = _tool_result_hash({"output": event.output})

        evidence = copy.deepcopy(record.tool_evidence_json) or {"schema_version": EVIDENCE_SCHEMA}
        existing = evidence.get(event.phase)
        if existing is not None:
            if _content_without_sequence(existing) != _content_without_sequence(payload):
                raise OpenClawToolEvidenceError(
                    "OPENCLAW_TOOL_EVENT_CONFLICT",
                    f"call {event.tool_call_id!r} already has different {event.phase} evidence",
                )
            return OpenClawToolEvidenceResult(record.state, False, frozenset())
        before = payload if event.phase == "before" else evidence.get("before")
        after = payload if event.phase == "after" else evidence.get("after")
        if (
            before is not None and after is not None
            and before["normalized"]["action_identity"] != after["action_identity"]
        ):
            raise OpenClawToolEvidenceError(
                "OPENCLAW_TOOL_EVENT_PARAMS_MISMATCH",
                f"call {event.tool_call_id!r} after-event input differs from its before",
            )
        evidence[event.phase] = payload
        record.tool_evidence_json = evidence
        db.flush()
        if record.state == "pending":
            # A before without its after is a call still running: only the
            # hard cap closes it.  Once the after is in, the ordinary binding
            # window runs from that moment.
            window = (
                CORRELATION_IN_FLIGHT_MAX_SECONDS if "after" not in evidence
                else CORRELATION_TTL_SECONDS
            )
            record.expires_at = self._clock() + timedelta(seconds=window)
        changed = frozenset({record.session_id}) if record.state == "bound" else frozenset()
        return OpenClawToolEvidenceResult(record.state, True, changed)

    @staticmethod
    def strong_identity(evidence: dict | None) -> str | None:
        """The call's shared action identity, only when a before proves it."""
        before = (evidence or {}).get("before")
        if not before or before["normalized"]["status"] != "supported":
            return None
        return before["normalized"]["action_identity"]


__all__ = [
    "EVIDENCE_SCHEMA",
    "OpenClawToolEvent",
    "OpenClawToolEvidenceError",
    "OpenClawToolEvidenceRecorder",
    "OpenClawToolEvidenceResult",
    "has_tool_evidence",
]
