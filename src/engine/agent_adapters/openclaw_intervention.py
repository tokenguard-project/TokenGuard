"""The operator's OpenClaw intervention configuration.

Strong OpenClaw intervention runs only from an explicit, operator-owned
configuration stored on the session (``Session.openclaw_intervention_json``):
which of the session's own findings are selected, at which level, under
which policy revision and execution scope, and whether it is enabled.

- Activation validates the level and that the operator saw the current
  policy revision, then plans the selection through the OpenClaw adapter
  before anything is written: an invalid selection writes nothing, a valid
  one replaces the whole configuration.
- Disabling keeps the configuration for audit and stops strong intervention.
- Every read re-checks the analysis: not ready -> ``not_ready``; a moved
  located revision -> ``stale`` (never silently re-selected); otherwise the
  plans are re-planned at the current revision.
- A selection is never written as a MANUAL confirmation.

The model never reaches this module: it is an operator-side service.
"""

from __future__ import annotations

import copy
import logging
from dataclasses import dataclass
from datetime import datetime
from typing import Literal

from sqlalchemy.orm import Session as DbSession

from src.engine.agent_adapters.contracts import InterventionCapability, InterventionPlan
from src.engine.agent_adapters.openclaw import (
    OpenClawAdapter,
    OpenClawAdapterError,
    OpenClawPlanRequest,
    _require_openclaw_session,
    _require_ready_analysis,
)
from src.engine.agent_adapters.openclaw_tool_evidence import OpenClawToolEvidenceRecorder
from src.engine.agent_adapters.openclaw_tools import OpenClawToolInput
from src.engine.detection.redundancy import kinds
from src.engine.detection.redundancy.cleanup_control import (
    CleanupControlService,
    CleanupTargetSpec,
)
from src.engine.diagnosis.policies import validate_level
from src.engine.platform.storage.models import OpenClawActionCorrelationRecord, Session
from src.harness.balance_followup import FollowupCoordinator
from src.harness.hooks.openclaw_runtime import (
    OpenClawFollowup,
    evaluate_openclaw_call,
    rebuild_ledger,
)

CONFIG_VERSION = "openclaw-intervention-v1"
logger = logging.getLogger(__name__)
InterventionStatus = Literal["none", "disabled", "not_ready", "stale", "active"]


class OpenClawInterventionError(ValueError):
    code: str

    def __init__(self, code: str, detail: str = "") -> None:
        self.code = code
        super().__init__(code if not detail else f"{code}: {detail}")


@dataclass(frozen=True)
class OpenClawInterventionState:
    status: InterventionStatus
    config: dict | None
    plans: tuple[InterventionPlan, ...] = ()
    reason_code: str | None = None


@dataclass(frozen=True)
class OpenClawToolCheck:
    decision: str
    intervention_status: InterventionStatus
    host_reply: dict | None = None
    context_text: str | None = None
    reason_code: str | None = None


class OpenClawInterventionService:
    """Activate, disable and read one session's intervention configuration."""

    def __init__(self, adapter: OpenClawAdapter) -> None:
        self._adapter = adapter

    def activate(
        self,
        db: DbSession,
        session_id: str,
        *,
        finding_ids: tuple[str, ...],
        policy_revision: str,
        level: str,
        workspace_dir: str | None,
        now: datetime,
        enabled: bool = True,
        followup_state_path: str | None = None,
    ) -> dict:
        try:
            validate_level(level)
        except ValueError as exc:
            raise OpenClawInterventionError(
                "OPENCLAW_INTERVENTION_LEVEL_INVALID", str(exc)
            ) from None
        if not isinstance(finding_ids, tuple) or not finding_ids:
            raise OpenClawInterventionError(
                "OPENCLAW_INTERVENTION_REQUEST_INVALID", "finding_ids must be a non-empty tuple"
            )
        session, located_revision, current_policy = _require_ready_analysis(db, session_id)
        if policy_revision != current_policy:
            raise OpenClawInterventionError(
                "OPENCLAW_INTERVENTION_POLICY_STALE",
                f"policy revision {policy_revision!r} is not the current {current_policy!r}",
            )
        # Plan first: an unknown, foreign or unresolvable finding raises
        # before the configuration is touched.
        self._plans(db, session_id, finding_ids, current_policy)
        config = {
            "version": CONFIG_VERSION,
            "enabled": bool(enabled),
            "finding_ids": list(finding_ids),
            "policy_revision": current_policy,
            "level": level,
            "scope": {"workspace_dir": workspace_dir},
            "located_revision": located_revision,
            "activated_at": now.isoformat(),
        }
        if followup_state_path is not None:
            config["balance_followup"] = "observe"
            config["followup_state_path"] = followup_state_path
        session.openclaw_intervention_json = config
        db.flush()
        followup = self.followup(session_id, config)
        if followup is not None:
            # The operator's activation stands in for the host session start.
            followup.start(session_id)
        return dict(config)

    @staticmethod
    def followup(session_id: str, config: dict | None) -> OpenClawFollowup | None:
        """The session's observe-only balance followup, or ``None`` when off.

        OpenClaw keys every event by the host's own session id, so the
        product session and the host session are the same id.
        """
        if not config or not config.get("enabled") or config.get("balance_followup") != "observe":
            return None
        return OpenClawFollowup(
            FollowupCoordinator(
                config["followup_state_path"],
                product_session_id=session_id,
                policy_revision=config["policy_revision"],
                mode="observe",
            )
        )

    # Followup only observes: a failure while observing is logged and never
    # reaches the bridge reply or the host.

    @classmethod
    def _session_followup(cls, db: DbSession, session_id: str) -> OpenClawFollowup | None:
        session = db.get(Session, session_id)
        config = session.openclaw_intervention_json if session is not None else None
        return cls.followup(session_id, config)

    @classmethod
    def observe_user_turn(cls, db: DbSession, session_id: str) -> bool:
        """One user message's run boundary; whether the session observes."""
        try:
            followup = cls._session_followup(db, session_id)
            if followup is not None:
                followup.user_turn(session_id)
            return followup is not None
        except Exception:  # noqa: BLE001
            logger.warning("OpenClaw followup observation failed", exc_info=True)
            return False

    @classmethod
    def observe_tool_event(
        cls,
        db: DbSession,
        session_id: str,
        tool_call_id: str,
        phase: str,
        *,
        workspace_dir: str | None,
    ) -> None:
        """Feed one newly recorded tool event, from its recorded evidence."""
        try:
            followup = cls._session_followup(db, session_id)
            if followup is None:
                return
            record = (
                db.query(OpenClawActionCorrelationRecord)
                .filter(OpenClawActionCorrelationRecord.tool_call_id == tool_call_id)
                .one()
            )
            evidence = record.tool_evidence_json or {}
            before = evidence.get("before")
            if not before:
                return
            normalized = OpenClawToolInput(**before["normalized"], evidence=before["evidence"])
            if phase == "before":
                followup.before(session_id, tool_call_id, normalized,
                                workspace_dir=workspace_dir)
            else:
                followup.after(session_id, tool_call_id, normalized,
                               workspace_dir=workspace_dir,
                               outcome=evidence["after"]["outcome"])
        except Exception:  # noqa: BLE001
            logger.warning("OpenClaw followup observation failed", exc_info=True)

    @classmethod
    def observe_gate_deny(
        cls, db: DbSession, session_id: str, tool_call_id: str, block_reason: str
    ) -> None:
        """Keep the deny the gate answered until the host reports the block."""
        try:
            followup = cls._session_followup(db, session_id)
            if followup is not None:
                followup.gate_denied(session_id, tool_call_id, block_reason)
        except Exception:  # noqa: BLE001
            logger.warning("OpenClaw followup observation failed", exc_info=True)

    def disable(self, db: DbSession, session_id: str) -> dict:
        session = _require_openclaw_session(db, session_id)
        config = session.openclaw_intervention_json
        if not config:
            raise OpenClawInterventionError(
                "OPENCLAW_INTERVENTION_NOT_CONFIGURED",
                f"session {session_id!r} has no intervention configuration",
            )
        session.openclaw_intervention_json = {**config, "enabled": False}
        db.flush()
        return dict(session.openclaw_intervention_json)

    def read(self, db: DbSession, session_id: str) -> dict | None:
        config = _require_openclaw_session(db, session_id).openclaw_intervention_json
        return dict(config) if config else None

    def state(
        self,
        db: DbSession,
        session_id: str,
        *,
        capability: InterventionCapability = InterventionCapability.PRE_TOOL_DENY,
        ready: tuple[int, str] | None = None,
    ) -> OpenClawInterventionState:
        config = self.read(db, session_id)
        if config is None:
            return OpenClawInterventionState(status="none", config=None)
        if not config.get("enabled"):
            return OpenClawInterventionState(status="disabled", config=config)
        if ready is not None:
            # The caller resolved the revisions in this transaction already;
            # re-checking would repeat the whole readiness query chain.
            located_revision, current_policy = ready
        else:
            try:
                _session, located_revision, current_policy = _require_ready_analysis(
                    db, session_id
                )
            except OpenClawAdapterError as error:
                return OpenClawInterventionState(
                    status="not_ready", config=config, reason_code=error.code
                )
        if (
            located_revision != config.get("located_revision")
            or current_policy != config.get("policy_revision")
        ):
            return OpenClawInterventionState(
                status="stale", config=config, reason_code="OPENCLAW_INTERVENTION_STALE"
            )
        plans = self._plans(
            db, session_id, tuple(config["finding_ids"]), current_policy,
            capability=capability,
        )
        return OpenClawInterventionState(status="active", config=config, plans=plans)

    def check_tool_call(
        self, db: DbSession, session_id: str, tool_call_id: str
    ) -> "OpenClawToolCheck":
        """Gate one registered call from its verified before evidence.

        Ordinary selections become plans only while the configuration is
        active; real cancel/kill confirmations are read separately and stay
        in force when the analysis revision moves.  Enabled and level bound
        both channels: with no configuration, or disabled, nothing is
        strongly enforced.
        """
        record = (
            db.query(OpenClawActionCorrelationRecord)
            .filter(OpenClawActionCorrelationRecord.tool_call_id == tool_call_id)
            .one_or_none()
        )
        if record is None or record.session_id != session_id:
            raise OpenClawInterventionError(
                "OPENCLAW_TOOL_CHECK_CALL_UNKNOWN",
                f"call {tool_call_id!r} is not registered for session {session_id!r}",
            )
        before = (record.tool_evidence_json or {}).get("before")
        if record.state not in ("pending", "bound") or not before:
            raise OpenClawInterventionError(
                "OPENCLAW_TOOL_CHECK_EVIDENCE_REQUIRED",
                f"call {tool_call_id!r} has no verified before evidence",
            )
        normalized = OpenClawToolInput(**before["normalized"], evidence=before["evidence"])
        state = self.state(db, session_id)
        if state.status in ("none", "disabled"):
            return OpenClawToolCheck(decision="allow", intervention_status=state.status)
        config = state.config or {}
        confirmed = self._adapter.confirmed_target_map(db, session_id)
        result = evaluate_openclaw_call(
            normalized,
            session_id=session_id,
            plans=state.plans,
            confirmed=confirmed.targets,
            level=config["level"],
            ledger=rebuild_ledger(
                db, session_id, activated_at=datetime.fromisoformat(config["activated_at"])
            ),
        )
        return OpenClawToolCheck(
            decision=result.decision,
            host_reply=result.host_reply,
            context_text=result.context_text,
            reason_code=result.reason_code or state.reason_code,
            intervention_status=state.status,
        )

    def request_supervised_cancel(
        self, db: DbSession, session_id: str, tool_call_id: str, *, now: datetime
    ) -> dict:
        """Create the cleanup request for one supervised execution, authorized.

        The call must have started a supervised execution (its evidence holds
        the execution id), the active selection must contain a real finding
        for that exact action identity, and that finding's kind must be
        allowed in flight (E-r2 is not).  The cleanup request and target are
        created and activated, and the authorization snapshot -- request,
        target, finding, category, kind, policy revision, plan, identity and
        execution -- is written into the call's evidence in the same
        transaction.  Nothing is guessed from the command alone.
        """
        state = self.state(db, session_id)
        if state.status != "active":
            raise OpenClawInterventionError(
                "OPENCLAW_SUPERVISED_CANCEL_NOT_ACTIVE",
                f"session {session_id!r} intervention is {state.status}",
            )
        record = (
            db.query(OpenClawActionCorrelationRecord)
            .filter(OpenClawActionCorrelationRecord.tool_call_id == tool_call_id)
            .one_or_none()
        )
        evidence = copy.deepcopy(record.tool_evidence_json) if record is not None else None
        execution_id = ((evidence or {}).get("execution") or {}).get("execution_id")
        identity = OpenClawToolEvidenceRecorder.strong_identity(evidence)
        if record is None or record.session_id != session_id or not execution_id or not identity:
            raise OpenClawInterventionError(
                "OPENCLAW_SUPERVISED_EXECUTION_UNKNOWN",
                f"call {tool_call_id!r} started no supervised execution in this session",
            )
        if evidence.get("cancel"):
            raise OpenClawInterventionError(
                "OPENCLAW_SUPERVISED_CANCEL_DUPLICATE",
                f"call {tool_call_id!r} already has a cancel request",
            )
        matching = [
            plan for plan in state.plans if plan.targets[0].action.action_id == identity
        ]
        if len(matching) != 1:
            raise OpenClawInterventionError(
                "OPENCLAW_SUPERVISED_CANCEL_UNAUTHORIZED",
                f"no selected finding names the identity of call {tool_call_id!r}",
            )
        plan = matching[0]
        target = plan.targets[0]
        if not kinds.allows_in_flight(target.kind):
            raise OpenClawInterventionError(
                "OPENCLAW_SUPERVISED_CANCEL_KIND_REFUSED",
                f"a {target.kind} finding may only be denied before the call",
            )
        control = CleanupControlService(db)
        request = control.create_request(
            session_id,
            f"openclaw-supervised-cancel:{tool_call_id}",
            [
                CleanupTargetSpec(
                    finding_id=target.finding_id,
                    target_kind="tool_execution",
                    action_identity=identity,
                    supervised_execution_id=execution_id,
                )
            ],
            now,
        )
        if control.activate_request(session_id, request.request_id, now) is None:
            raise OpenClawInterventionError(
                "OPENCLAW_SUPERVISED_CANCEL_REQUEST_FAILED",
                f"cleanup request for call {tool_call_id!r} could not be activated",
            )
        snapshot = {
            "request_id": request.request_id,
            "target_id": request.targets[0].target_id,
            "finding_id": target.finding_id,
            "category": target.category,
            "kind": target.kind,
            "policy_revision": plan.policy_revision,
            "plan_id": plan.plan_id,
            "action_identity": identity,
            "execution_id": execution_id,
            "requested_at": now.isoformat(),
        }
        evidence["cancel"] = snapshot
        record.tool_evidence_json = evidence
        db.flush()
        return dict(snapshot)

    def _plans(
        self,
        db: DbSession,
        session_id: str,
        finding_ids: tuple[str, ...],
        policy: str,
        capability: InterventionCapability = InterventionCapability.PRE_TOOL_DENY,
    ) -> tuple[InterventionPlan, ...]:
        return self._adapter.plan_selected(
            db,
            OpenClawPlanRequest(
                session_id=session_id,
                finding_ids=finding_ids,
                policy_revision=policy,
                capability=capability,
            ),
        )


__all__ = [
    "CONFIG_VERSION",
    "OpenClawInterventionError",
    "OpenClawInterventionService",
    "OpenClawInterventionState",
    "OpenClawToolCheck",
]
