"""Unified native online session: identity, facts and delivery (C32).

This module is the engine-side half of the approved runner.  It only accepts
injected dependencies: a :class:`Binding` carries the scope, the ablation arm,
the trajectory ledger, the audit path and the semantic bundle; the graph
context is supplied by the caller; the serialised C31 transaction is injected
with :meth:`NativeSession.attach_transaction` and never imported from the
harness.  The engine therefore has no reverse dependency on ``src.harness``.

The scope tuple order is host, run, session, actor, generation.  The build
number is kept separately in ``version`` and the policy revision in
``revision``; neither is folded into the tuple.  One trajectory owns exactly
one ledger, while each actor gets its own detection graph.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol

from src.engine.agent_adapters.harness_identity import (
    supports_harness_version,
    supports_user_plugin_version,
)
from src.engine.balance.online_proof import PreProof, canonical_request_digest
from src.engine.balance.lightweight_loop import (
    BalanceDecision,
    BalanceDecisionKind,
)
from src.engine.detection.redundancy.online_engine import FinalizeResult
from src.engine.detection.redundancy.online_governor import (
    GovernanceAuditRecord,
    GovernanceDecision,
    OnlineGovernor,
)
from src.engine.detection.redundancy.online_policy import (
    AblationArm,
    BehaviorMajorClass,
    InterventionAction,
    OnlineDeliveryPayload,
    OnlinePolicyConfig,
    parse_arm,
)
from src.engine.detection.redundancy.online_runtime import (
    POLICY_REVISION,
    ROLE_F6,
    ROLE_INTENT,
    SemanticRuntime,
    build_governor,
)
from src.engine.modeling.graph.direct_agent import DirectGraphContext
from src.engine.modeling.metrics.rq4_accounting import (
    RawUsageRecord,
    TrajectoryLedger,
    TrajectorySummary,
    UsageRole,
    make_attempt_id,
    normalize_usage,
)
from src.engine.modeling.observation.records import PendingCall, ReplayEvent

__all__ = [
    "Binding",
    "MemoryTransaction",
    "NativeSession",
    "SessionTransaction",
    "TransactionConflict",
    "bind_sink",
    "open_session",
    "project_event_to_binding",
]

Platform = Literal["windows", "posix"]
Facts = Mapping[str, object]
_ReceiptStage = Literal["written", "host_applied", "model_visible"]
_DELIVERY_ACTIONS = frozenset(
    {InterventionAction.REMIND_POST, InterventionAction.GUIDE_POST}
)
_RECEIPT_STAGES = frozenset({"written", "host_applied", "model_visible"})
_PLATFORMS = frozenset({"windows", "posix"})
_OVERHEAD_ROLES = frozenset({ROLE_INTENT, ROLE_F6})
_TOOL_KINDS = frozenset(
    {"tool_call", "tool_result", "tool_use", "tool_response"}
)
_NON_REPLY_KINDS = frozenset(
    {
        "tool_call",
        "tool_result",
        "tool_use",
        "tool_response",
        "reasoning",
        "thinking",
        "stream",
        "reminder",
        "synthetic",
    }
)
_SYNTHETIC_REFS = frozenset({"reminder", "synthetic", "stream", "reasoning"})
_USER_ORIGINS = frozenset({"human", "user"})
_REPLY_ROLES = frozenset({"assistant", "agent", "model"})
_REPLY_ORIGINS = frozenset({"agent", "assistant", "model"})
_LIFECYCLE_KINDS = frozenset(
    {"context_trim", "context_reset", "compaction"}
)


class TransactionConflict(RuntimeError):
    """The injected C31 cell refused this event.

    The engine raises it without knowing whether the durable store rejected a
    conflicting digest, a stale epoch or a lost owner; the reason is carried
    for the caller's diagnostic only.
    """

    def __init__(self, reason: str = "transaction_conflict") -> None:
        self.reason = reason
        super().__init__(reason)


class SessionTransaction(Protocol):
    """The C31 surface the engine needs, supplied by the approved runner."""

    def transact(
        self,
        *,
        event_id: str,
        digest: str,
        compute: Callable[[int], dict[str, object]],
    ) -> Mapping[str, object]:
        ...

    def ack(
        self, *, delivery_id: str, stage: str, evidence_id: str
    ) -> bool:
        ...


@dataclass(frozen=True)
class Binding:
    """The complete identity and dependency set of one native session.

    ``scope`` is ``(host, run, session, actor, generation)``.  ``version`` is
    the build number and ``revision`` the policy revision.  ``semantic`` is
    ``None`` only for arms that need no semantic tier (VANILLA).  ``ledger``
    is shared by every actor of one trajectory; ``audit_path`` is the only
    audit sink.  ``path_platform`` is ``None`` when the host did not prove it.
    ``user_plugin_mode`` defaults to ``False`` and, when ``True``, allows any
    non-empty version string for supported hosts while preserving ``version``
    unchanged.
    """

    scope: tuple[str, str, str, str, int]
    version: str
    arm: AblationArm
    revision: str
    ledger: TrajectoryLedger
    audit_path: Path
    semantic: SemanticRuntime | None
    capabilities: frozenset[str]
    path_platform: Platform | None
    policy_config: OnlinePolicyConfig | None = None
    user_plugin_mode: bool = False


# ---------------------------------------------------------------------------
# Small shared helpers
# ---------------------------------------------------------------------------


def _text(value: object) -> str | None:
    if isinstance(value, str) and value.strip():
        return value
    return None


def _mapping(value: object) -> Mapping[str, object] | None:
    return value if isinstance(value, Mapping) else None


def _json_safe(value: object) -> object:
    """Reduce a decision fragment to the JSON vocabulary of the receipt."""

    if value is None or isinstance(value, (bool, int, str, float)):
        return value
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_json_safe(item) for item in value]
    enum_value = getattr(value, "value", None)
    if isinstance(enum_value, (str, int, bool)):
        return enum_value
    return str(value)


def _canonical(value: object) -> str:
    return json.dumps(
        _json_safe(value),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )


def _digest(value: object) -> str:
    return hashlib.sha256(_canonical(value).encode("utf-8")).hexdigest()


def _resolve_arm(raw: object) -> AblationArm:
    if isinstance(raw, AblationArm):
        return raw
    if raw is None or isinstance(raw, str):
        return parse_arm(raw, require_explicit=True)
    raise ValueError("invalid_arm")


def _check_scope(scope: object) -> tuple[str, str, str, str, int]:
    if not isinstance(scope, tuple) or len(scope) != 5:
        raise ValueError("invalid_scope")
    host, run, session, actor, generation = scope
    for value in (host, run, session, actor):
        if not isinstance(value, str) or not value:
            raise ValueError("invalid_scope")
    if (
        isinstance(generation, bool)
        or not isinstance(generation, int)
        or generation < 0
    ):
        raise ValueError("invalid_scope")
    return (host, run, session, actor, generation)


def _validate_binding(binding: object) -> tuple[AblationArm, tuple]:
    if not isinstance(binding, Binding):
        raise TypeError("binding must be a Binding")
    scope = _check_scope(binding.scope)
    if not isinstance(binding.version, str) or not binding.version.strip():
        raise ValueError("invalid_version")
    if not isinstance(binding.user_plugin_mode, bool):
        raise ValueError("invalid_user_plugin_mode")
    host = scope[0]
    version_ok = (
        supports_user_plugin_version(host, binding.version)
        if binding.user_plugin_mode
        else supports_harness_version(host, binding.version)
    )
    if not version_ok:
        # The declared host and build must match one exact J7 lock.  The
        # confirmed claude_code alias is accepted by the shared identity
        # module; an unknown host or an unlocked version is rejected here,
        # before the first event ever reaches the governor.
        raise ValueError(
            "unknown_host_version: "
            f"host={host!r} version={binding.version!r}"
        )
    if not isinstance(binding.revision, str) or not binding.revision.strip():
        raise ValueError("invalid_revision")
    if binding.revision != POLICY_REVISION:
        raise ValueError("revision_mismatch")
    if binding.path_platform is not None:
        if binding.path_platform not in _PLATFORMS:
            raise ValueError("invalid_platform")
    if not isinstance(binding.audit_path, Path):
        raise ValueError("invalid_audit_path")
    if binding.semantic is not None:
        if not isinstance(binding.semantic, SemanticRuntime):
            raise ValueError("invalid_semantic")
        if binding.semantic.revision != binding.revision:
            raise ValueError("revision_mismatch")
    if binding.policy_config is not None:
        if not isinstance(binding.policy_config, OnlinePolicyConfig):
            raise ValueError("invalid_policy_config")
        if binding.policy_config.policy_revision != binding.revision:
            raise ValueError("revision_mismatch")
    if not callable(getattr(binding.ledger, "record_usage", None)):
        raise ValueError("invalid_ledger")
    return _resolve_arm(binding.arm), scope


class MemoryTransaction:
    """The minimal in-process cell for one session's inner scope.

    It is the default cell when no runner store is attached, and it is also
    the inner-scope deduplication layer a runner-owned ``session_dispatch``
    uses: the session's own event ids are memoised here while the one durable
    ``ReceiptStore.transact`` owns persistence.  Accepted acknowledgements are
    buffered so the runner can fold exactly the fresh triplets into that same
    outer commit; a replay of the outer event never re-enters the callback and
    therefore never drains a duplicate confirmation.
    """

    def __init__(self) -> None:
        self._events: dict[str, tuple[str, dict[str, object]]] = {}
        self._acks: dict[tuple[str, str], str] = {}
        self._pending_acks: list[tuple[str, str, str]] = []
        self._seq = 0

    def transact(
        self,
        *,
        event_id: str,
        digest: str,
        compute: Callable[[int], dict[str, object]],
    ) -> Mapping[str, object]:
        existing = self._events.get(event_id)
        if existing is not None:
            stored_digest, body = existing
            if stored_digest != digest:
                raise TransactionConflict("event_id_conflict")
            return body
        self._seq += 1
        body = _json_safe(compute(self._seq))
        assert isinstance(body, dict)
        self._events[event_id] = (digest, body)
        return body

    def ack(self, *, delivery_id: str, stage: str, evidence_id: str) -> bool:
        key = (delivery_id, stage)
        existing = self._acks.get(key)
        if existing is not None:
            if existing != evidence_id:
                raise TransactionConflict("ack_conflict")
            return False
        self._acks[key] = evidence_id
        self._pending_acks.append((delivery_id, stage, evidence_id))
        return True

    def drain_acks(self) -> list[tuple[str, str, str]]:
        """Return and clear the confirmations accepted since the last drain."""

        pending = self._pending_acks
        self._pending_acks = []
        return pending


# Backwards-compatible private alias; existing callers keep the old name.
_MemoryTransaction = MemoryTransaction


class _LedgerSink:
    """Turn one C9 attempt row into one C12 raw usage record.

    The attempt identity is the structured four-element vector
    ``[run, actor, request, attempt]`` emitted by the transport binding.  A
    row from another run/actor, a non-overhead role or a malformed key is
    recorded as an unmeasurable group issue instead of being billed to the
    main ledger.
    """

    def __init__(
        self,
        binding: Binding,
        *,
        chained_emit: Callable[[Mapping[str, object]], None] | None = None,
    ) -> None:
        self._run = str(binding.scope[1])
        self._actor = str(binding.scope[3])
        self._ledger = binding.ledger
        self._chained_emit = chained_emit
        self._intent_model = (
            binding.semantic.intent_model
            if binding.semantic is not None
            else None
        )
        self._f6_model = (
            binding.semantic.f6_model
            if binding.semantic is not None
            else None
        )

    def _issue(self, request_key: str, reason: str) -> None:
        self._ledger.usage_issues.append((request_key, reason))

    def _identity(self, raw: object) -> tuple[str, str, str, int] | None:
        parts: object = raw
        if isinstance(raw, str):
            try:
                parts = json.loads(raw)
            except (TypeError, ValueError):
                return None
        if not isinstance(parts, (list, tuple)) or len(parts) != 4:
            return None
        run, actor, request, attempt_no = parts
        if not isinstance(run, str) or not isinstance(actor, str):
            return None
        if not isinstance(request, str) or not request:
            return None
        if isinstance(attempt_no, bool) or not isinstance(attempt_no, int):
            return None
        if attempt_no < 1:
            return None
        return run, actor, request, attempt_no

    def __call__(self, row: Mapping[str, object]) -> None:
        identity = self._identity(row.get("attempt_id"))
        if identity is None:
            self._issue("<unknown>", "attempt_id_invalid")
            return
        run, actor, request, attempt_no = identity
        if run != self._run or actor != self._actor:
            self._issue(request, "identity_mismatch")
            return
        role = row.get("role")
        role_name = role.value if isinstance(role, UsageRole) else str(role or "")
        if role_name == "provider":
            role_name = ROLE_INTENT
        elif role_name == "verifier":
            role_name = ROLE_F6
        if role_name not in _OVERHEAD_ROLES:
            self._issue(request, "role_not_overhead")
            return
        model_id = _text(row.get("model_id"))
        if model_id is None:
            model_id = (
                self._intent_model
                if role_name == ROLE_INTENT
                else self._f6_model
            )
        if _text(model_id) is None:
            self._issue(request, "model_unknown")
            return
        status = row.get("status")
        if status not in {"ok", "error", "timeout", "unknown"}:
            status = "unknown"
        revision = row.get("revision")
        if isinstance(revision, bool) or not isinstance(revision, int):
            revision = 0
        if revision < 0:
            revision = 0
        usage = _mapping(row.get("usage")) or {}

        def count(name: str) -> int | None:
            value = usage.get(name)
            if isinstance(value, bool) or not isinstance(value, int):
                return None
            return value if value >= 0 else None

        def applicable(name: str) -> bool:
            # Only an explicit boolean ``False`` proves the cache direction
            # does not apply.  A missing or non-boolean marker is unknown and
            # must stay applicable so a missing count is not folded to zero.
            return usage.get(name) is not False

        latency = row.get("latency_ms")
        if (
            isinstance(latency, bool)
            or not isinstance(latency, (int, float))
            or latency < 0
        ):
            latency = None
        record = RawUsageRecord(
            role=UsageRole(role_name),
            model_id=str(model_id),
            attempt_id=make_attempt_id(run, actor, request, attempt_no),
            status=status,
            input_tokens=count("input_tokens"),
            output_tokens=count("output_tokens"),
            cache_read_tokens=count("cache_read_tokens"),
            cache_write_tokens=count("cache_write_tokens"),
            input_includes_cache=(usage.get("input_includes_cache") is True),
            latency_ms=float(latency) if latency is not None else None,
            price_version=str(row.get("price_version") or "v1"),
            read_applicable=applicable("read_applicable"),
            write_applicable=applicable("write_applicable"),
        )
        try:
            # Apply the normalize_usage contract before storing: a cache
            # direction that is not applicable but carries a positive count
            # is a contradiction, not a structural zero.
            normalize_usage(record)
            self._ledger.record_usage(record, revision=revision)
        except ValueError as exc:
            self._issue(
                request,
                getattr(exc, "code", None)
                or str(exc)
                or "usage_conflict",
            )
            return
        if self._chained_emit is not None:
            forwarded = dict(row)
            forwarded.setdefault(
                "lifecycle", "pending" if revision == 0 else "terminal"
            )
            self._chained_emit(forwarded)


def bind_sink(binding: Binding) -> Callable[[Mapping[str, object]], None]:
    """Bind the ledger sink that replaces ``SemanticRuntime.emit``.

    The returned callable must be installed before the governor is
    constructed (``open_session`` does), so no semantic request is ever
    accounted by the main-model path.  Any caller-supplied ``semantic.emit``
    callback (such as a telemetry flusher) is chained rather than discarded.
    """

    _validate_binding(binding)
    prior_emit = (
        binding.semantic.emit
        if binding.semantic is not None
        and callable(binding.semantic.emit)
        and not isinstance(binding.semantic.emit, _LedgerSink)
        else None
    )
    return _LedgerSink(binding, chained_emit=prior_emit)


def project_event_to_binding(
    event: Mapping[str, object],
    binding: Binding,
) -> dict[str, object]:
    """Project an adopted host event onto *binding*'s immutable scope.

    Original host identity fields are preserved under
    ``adopted_host_identity`` without mutating *event*, while outer and
    nested hook payload session coordinates are aligned to ``binding.scope``.
    """

    if not isinstance(event, Mapping):
        raise TypeError("event must be a mapping")
    _resolve_arm, scope = _validate_binding(binding)
    _host, bound_run, bound_session, bound_actor, _gen = scope
    orig_session = _text(event.get("session_id"))
    orig_run = _text(event.get("run_id"))
    raw_agent = event.get("agent")
    orig_actor = (
        _text(event.get("actor"))
        or _text(event.get("agent_id"))
        or (_text(raw_agent) if isinstance(raw_agent, str) else None)
    )

    projected = dict(event)
    projected["session_id"] = bound_session
    if "run_id" in projected or orig_run is not None:
        projected["run_id"] = bound_run
    if orig_actor is not None:
        if "actor" in projected:
            projected["actor"] = bound_actor
        if "agent_id" in projected:
            projected["agent_id"] = bound_actor
        if isinstance(projected.get("agent"), str):
            projected["agent"] = bound_actor
    payload = projected.get("payload")
    if isinstance(payload, Mapping):
        nested = dict(payload)
        if "session_id" in nested or orig_session is not None:
            nested["session_id"] = bound_session
        projected["payload"] = nested
    projected["adopted_host_identity"] = {
        "session_id": orig_session,
        "run_id": orig_run,
        "actor": orig_actor,
    }
    return projected


# ---------------------------------------------------------------------------
# Decision serialisation through the C31 receipt body
# ---------------------------------------------------------------------------


def _decision_body(decision: GovernanceDecision) -> dict[str, object]:
    payload = None
    if decision.payload is not None:
        item = decision.payload
        payload = {
            "delivery_id": item.delivery_id,
            "session_id": item.session_id,
            "call_id": item.call_id,
            "policy_subtype": item.policy_subtype,
            "raw_subtype": item.raw_subtype,
            "major_class": item.major_class.value,
            "action": item.action.value,
            "message": item.message,
            "policy_revision": item.policy_revision,
            "stage": item.stage,
            "evidence_summary": item.evidence_summary,
        }
    balance = None
    if decision.balance is not None:
        item = decision.balance
        balance = {
            "decision": item.decision.value,
            "allow_execution": item.allow_execution,
            "persistence_count": item.persistence_count,
            "linked_first_delivery_id": item.linked_first_delivery_id,
            "is_false_positive": item.is_false_positive,
            "guidance_message": item.guidance_message,
            "reason": item.reason,
        }
    body: dict[str, object] = {
        "allow_execution": decision.allow_execution,
        "action": decision.action.value,
        "payload": payload,
        "balance": balance,
        "audit": decision.audit.to_dict(),
    }
    if decision.hit is not None:
        body["hit"] = {
            "unit_id": decision.hit.unit_id,
            "node_id": decision.hit.node_id,
            "call_id": decision.hit.call_id,
            "policy_subtype": decision.hit.subtype.policy_subtype,
            "raw_subtype": decision.hit.subtype.raw_subtype,
            "stage": decision.hit.stage,
        }
    return body


def _decision_from_body(body: Mapping[str, object]) -> GovernanceDecision:
    audit_raw = _mapping(body.get("audit")) or {}
    fields = {
        item.name for item in dataclasses.fields(GovernanceAuditRecord)
    }
    audit = GovernanceAuditRecord(
        **{key: value for key, value in audit_raw.items() if key in fields}
    )
    payload = None
    raw_payload = _mapping(body.get("payload"))
    if raw_payload is not None:
        payload = OnlineDeliveryPayload(
            delivery_id=str(raw_payload.get("delivery_id") or ""),
            session_id=str(raw_payload.get("session_id") or ""),
            call_id=(
                raw_payload.get("call_id")
                if isinstance(raw_payload.get("call_id"), str)
                else None
            ),
            policy_subtype=str(raw_payload.get("policy_subtype") or ""),
            raw_subtype=str(raw_payload.get("raw_subtype") or ""),
            major_class=BehaviorMajorClass(
                str(raw_payload.get("major_class"))
            ),
            action=InterventionAction(str(raw_payload.get("action"))),
            message=str(raw_payload.get("message") or ""),
            policy_revision=str(raw_payload.get("policy_revision") or ""),
            stage=str(raw_payload.get("stage") or ""),
            evidence_summary=str(raw_payload.get("evidence_summary") or ""),
        )
    balance = None
    raw_balance = _mapping(body.get("balance"))
    if raw_balance is not None:
        try:
            balance = BalanceDecision(
                decision=BalanceDecisionKind(
                    str(raw_balance.get("decision"))
                ),
                allow_execution=bool(raw_balance.get("allow_execution")),
                persistence_count=int(
                    raw_balance.get("persistence_count") or 0
                ),
                linked_first_delivery_id=(
                    raw_balance.get("linked_first_delivery_id")
                    if isinstance(
                        raw_balance.get("linked_first_delivery_id"), str
                    )
                    else None
                ),
                is_false_positive=(
                    raw_balance.get("is_false_positive")
                    if isinstance(
                        raw_balance.get("is_false_positive"), bool
                    )
                    else None
                ),
                guidance_message=(
                    raw_balance.get("guidance_message")
                    if isinstance(raw_balance.get("guidance_message"), str)
                    else None
                ),
                reason=str(raw_balance.get("reason") or ""),
            )
        except (TypeError, ValueError):
            balance = None
    return GovernanceDecision(
        allow_execution=bool(body.get("allow_execution")),
        action=InterventionAction(str(body.get("action"))),
        hit=None,
        balance=balance,
        payload=payload,
        audit=audit,
    )


def _decisions_from_body(body: Mapping[str, object]) -> list[GovernanceDecision]:
    raw = body.get("decisions")
    if not isinstance(raw, (list, tuple)):
        return []
    return [
        _decision_from_body(item)
        for item in raw
        if isinstance(item, Mapping)
    ]


# ---------------------------------------------------------------------------
# The unified session
# ---------------------------------------------------------------------------


class NativeSession:
    """Drive one actor's governor through the approved runner contract."""

    def __init__(
        self,
        *,
        binding: Binding,
        governor: OnlineGovernor,
        arm: AblationArm,
        transaction: SessionTransaction | None = None,
    ) -> None:
        self._binding = binding
        self._governor = governor
        self._arm = arm
        self._transaction: SessionTransaction = (
            transaction if transaction is not None else MemoryTransaction()
        )
        self._gaps: list[dict[str, object]] = []
        self._attempt_digests: dict[str, str] = {}
        self._attempts: dict[tuple[str, str], str] = {}
        self._attempt_set: set[str] = set()
        self._issued: set[str] = set()
        self._delivery_meta: dict[str, dict[str, object]] = {}
        self._active_delivery: dict[tuple[str, str], str] = {}
        self._queued: dict[str, dict[str, object]] = {}
        self._consumed: set[str] = set()
        self._expired: set[str] = set()
        self._seen_replies: set[tuple[str, str]] = set()
        self._seen_turn_end: set[str] = set()
        # Detection finalize happens once; the usage report is held apart so a
        # deferred finish can sync timings without summarizing and a later
        # normal finish can still build the one report from the ledger.
        self._final_result: FinalizeResult | None = None
        self._final_summary: TrajectorySummary | None = None
        self._summary_ready = False
        self._finalize_calls = 0
        # A runner-owned session defers the shared-ledger report: its daily
        # session-end finish only finalizes detection and syncs this actor's
        # timings.  A direct/legacy session keeps summarizing by default.
        self._defer_summary = False

    # -- identity ----------------------------------------------------------

    @property
    def binding(self) -> Binding:
        return self._binding

    @property
    def governor(self) -> OnlineGovernor:
        return self._governor

    @property
    def detection_session(self):
        return self._governor._session

    @property
    def arm(self) -> AblationArm:
        return self._arm

    @property
    def ledger(self) -> TrajectoryLedger:
        return self._binding.ledger

    @property
    def scope(self) -> tuple[str, str, str, str, int]:
        return self._binding.scope

    @property
    def version(self) -> str:
        return self._binding.version

    @property
    def revision(self) -> str:
        return self._binding.revision

    @property
    def capabilities(self) -> frozenset[str]:
        return self._binding.capabilities

    @property
    def path_platform(self) -> Platform | None:
        return self._binding.path_platform

    @property
    def session_id(self) -> str:
        return self._governor.session_id

    @property
    def gaps(self) -> tuple[dict[str, object], ...]:
        return tuple(self._gaps)

    @property
    def pending_deliveries(self) -> tuple[str, ...]:
        return tuple(self._queued)

    @property
    def finalize_calls(self) -> int:
        return self._finalize_calls

    def attach_transaction(
        self,
        transaction: SessionTransaction,
        *,
        defer_summary: bool = False,
    ) -> None:
        """Install the runner-owned C31 cell before any dispatch.

        ``defer_summary=True`` marks this instance as runner-owned: the daily
        session-end ``finish()`` then finalizes detection and syncs this
        actor's timings without building the shared-ledger report, which the
        runner requests once after every actor is complete.  The default keeps
        the historical per-call behaviour for direct and legacy callers.
        """

        if not callable(getattr(transaction, "transact", None)):
            raise ValueError("invalid_transaction")
        self._transaction = transaction
        self._defer_summary = bool(defer_summary)

    def _note_gap(self, gap: str, **detail: object) -> None:
        self._gaps.append({"gap": gap, **detail})

    def call_key(
        self,
        *,
        turn: str,
        batch_id: str | None = None,
        message_id: str | None = None,
        call_id: str | None = None,
        attempt: str | None = None,
    ) -> str:
        """The internal call identity: one JSON vector, never a bare seq."""

        host, run, _session, actor, generation = self.scope
        return json.dumps(
            [
                run,
                actor,
                generation,
                str(turn),
                str(batch_id or ""),
                str(message_id or ""),
                str(call_id or ""),
                str(attempt or ""),
            ],
            ensure_ascii=False,
            separators=(",", ":"),
        )

    @staticmethod
    def _message_id(event: ReplayEvent) -> str:
        source = event.source_ref if isinstance(event.source_ref, Mapping) else {}
        for key in ("message_id", "messageId"):
            value = source.get(key)
            if isinstance(value, str) and value:
                return value
        return event.event_id

    def _unit_id(self, turn: str, message_id: str) -> str:
        return json.dumps(
            [list(self.scope), turn, message_id],
            ensure_ascii=False,
            separators=(",", ":"),
        )

    def _transact(
        self,
        *,
        event_id: str,
        digest: str,
        compute: Callable[[int], dict[str, object]],
    ) -> Mapping[str, object]:
        return self._transaction.transact(
            event_id=event_id, digest=digest, compute=compute
        )

    def _isolated_decision(
        self,
        *,
        turn: str,
        attempt: str | None,
        call_id: str | None,
        reason: str,
        stage: str = "pre",
    ) -> GovernanceDecision:
        audit = GovernanceAuditRecord(
            delivery_id=None,
            session_id=self.session_id,
            turn_id=turn,
            call_id=call_id,
            stage=stage,
            detected=False,
            policy_subtype=None,
            raw_subtype=None,
            policy_action=None,
            balance_decision=None,
            allow_execution=True,
            decided_at=time.time(),
            attempt_id=attempt,
            reason_code=reason,
            # The isolated row names the same bound experiment identity as the
            # governor; it is never inferred from the model request or facts.
            ablation_arm=self._governor.ablation_arm,
            policy_revision=self._governor.policy_revision,
            config_digest=self._governor.config_digest,
        )
        return GovernanceDecision(
            allow_execution=True,
            action=InterventionAction.OBSERVE_ONLY,
            hit=None,
            balance=None,
            payload=None,
            audit=audit,
        )


    # -- pre ---------------------------------------------------------------

    def pre(
        self,
        *,
        turn: str,
        attempt: str,
        call: PendingCall,
        event: ReplayEvent,
        facts: Facts | None,
        pre_proof_resolver: Callable[[str], PreProof | None] | None = None,
    ) -> GovernanceDecision:
        """Predict one pending call inside the C31 write transaction.

        ``pre_proof_resolver`` is an optional internal seam for a trusted
        adapter: when the detector itself names a prior attempt for a rule-①
        repeat, the governor asks this resolver for that exact producer's
        proof.  Supplying it also withdraws the eager pre-build below, so the
        pre-built proof can never bypass the detector's own choice.
        """

        if not isinstance(turn, str) or not turn:
            raise ValueError("invalid_turn")
        if not isinstance(attempt, str) or not attempt:
            raise ValueError("invalid_attempt")
        if not isinstance(call, PendingCall):
            raise ValueError("invalid_call")
        if not isinstance(event, ReplayEvent):
            raise ValueError("invalid_event")
        if call.trace_id != self.session_id or event.trace_id != self.session_id:
            raise ValueError("foreign_session")

        message_id = self._message_id(event)
        key = self.call_key(
            turn=turn,
            batch_id=event.batch_id,
            message_id=message_id,
            call_id=call.call_id,
            attempt=attempt,
        )
        request_digest = canonical_request_digest(call)
        facts_map = facts if isinstance(facts, Mapping) else None
        tool_name, tool_input, cwd = self._pre_target(call, event, facts_map)
        # The transaction may already contain an allow for this event ID.
        # Check the actual target before consulting either replay cache.
        iso_detail = self._governor.detect_workspace_isolation_violation(
            tool_name=tool_name,
            tool_input=tool_input,
            cwd=cwd,
            attempt_id=attempt,
            ignore_started=True,
        )
        event_id = f"pre:{event.event_id}:{attempt}"
        if iso_detail is not None:
            iso_digest = _digest(
                {
                    "turn": turn,
                    "attempt": attempt,
                    "key": key,
                    "tool": tool_name,
                    "input": tool_input,
                    "cwd": cwd,
                    "request": request_digest,
                    "isolation": iso_detail,
                }
            )

            # Keep the normal transaction intact and replay identical
            # isolation refusals under their own request identity.
            event_id = f"pre-isolation:{event.event_id}:{iso_digest}"

            def _compute_iso() -> list[GovernanceDecision]:
                decision = self._governor.build_workspace_isolation_decision(
                    turn_id=turn,
                    attempt_id=attempt,
                    call=call,
                    event=event,
                    tool_name=tool_name,
                    tool_input=tool_input,
                    cwd=cwd,
                    iso_detail=iso_detail,
                )
                self._register_decisions([decision], turn=turn, attempt=attempt)
                return [decision]

            if attempt in self._attempt_set:
                return self._dispatch_decisions(
                    event_id=event_id,
                    digest=iso_digest,
                    stage="pre",
                    compute=_compute_iso,
                )[0]

        prior = self._attempt_digests.get(key)
        if prior is not None and prior != request_digest:
            digest = _digest(
                {
                    "op": "pre",
                    "turn": turn,
                    "attempt": attempt,
                    "key": key,
                    "mismatch": True,
                }
            )
            return self._dispatch_decisions(
                event_id=f"pre:{event.event_id}:{attempt}",
                digest=digest,
                stage="pre",
                compute=lambda: [
                    self._isolated_decision(
                        turn=turn,
                        attempt=attempt,
                        call_id=call.call_id,
                        reason="attempt_mismatch",
                    )
                ],
            )[0]
        self._attempt_digests[key] = request_digest
        self._attempts[(turn, call.call_id)] = attempt
        self._attempts[(turn, event.call_id or "")] = attempt
        self._attempt_set.add(attempt)

        digest = _digest(
            {
                "op": "pre",
                "turn": turn,
                "attempt": attempt,
                "key": key,
                "request": request_digest,
                "event": event.event_id,
            }
        )
        return self._dispatch_decisions(
            event_id=event_id,
            digest=iso_digest if iso_detail is not None else digest,
            stage="pre",
            compute=lambda: [
                self._compute_pre(
                    turn=turn,
                    attempt=attempt,
                    call=call,
                    event=event,
                    facts=facts_map,
                    pre_proof_resolver=pre_proof_resolver,
                )
            ],
        )[0]

    def _dispatch_decisions(
        self,
        *,
        event_id: str,
        digest: str,
        stage: str,
        compute: Callable[[], list[GovernanceDecision]],
    ) -> list[GovernanceDecision]:
        """Run one dispatch inside C31; replays reconstruct the receipt.

        The first compute returns the live decision objects (including their
        hit), while a replay returns the committed body.  Neither path runs
        detection twice for the same event digest.
        """

        holder: dict[str, list[GovernanceDecision]] = {}

        def body_for(seq: int) -> dict[str, object]:
            decisions = compute()
            holder["decisions"] = decisions
            return {
                "stage": stage,
                "decisions": [_decision_body(item) for item in decisions],
            }

        body = self._transact(
            event_id=event_id, digest=digest, compute=body_for
        )
        if "decisions" in holder:
            return holder["decisions"]
        return _decisions_from_body(body)

    @staticmethod
    def _pre_target(
        call: PendingCall, event: ReplayEvent, facts: Facts | None
    ) -> tuple[str, Mapping[str, object] | None, str | None]:
        tool_name = (
            _text(event.tool_name_raw)
            or _text(call.tool_name_raw)
            or (facts.get("tool_name") if facts is not None else None)
            or ""
        )
        tool_input = (
            _mapping(call.arguments)
            or _mapping(event.arguments)
            or (
                _mapping(facts.get("tool_input"))
                if facts is not None
                else None
            )
        )
        cwd = _text(event.cwd) or (
            _text(facts.get("cwd")) if facts is not None else None
        )
        return str(tool_name), tool_input, cwd

    def _compute_pre(
        self,
        *,
        turn: str,
        attempt: str,
        call: PendingCall,
        event: ReplayEvent,
        facts: Facts | None,
        pre_proof_resolver: Callable[[str], PreProof | None] | None = None,
    ) -> GovernanceDecision:
        # A resolver means the trusted adapter wants the governor to ask for
        # the detector-named producer.  Building a proof eagerly here would
        # hand it the adapter's producer instead, which could differ.
        pre_proof = None
        if pre_proof_resolver is None and facts is not None:
            pre_proof = self._governor.build_pre_proof(
                attempt_id=attempt, call=call, facts=facts
            )
        tool_name, tool_input, cwd = self._pre_target(call, event, facts)
        if facts is None:
            self._note_gap("facts_missing", event_id=event.event_id)
        if cwd is None:
            self._note_gap("cwd_missing", event_id=event.event_id)
        if self.path_platform is None:
            self._note_gap("platform_unknown", event_id=event.event_id)
        is_final: bool | None = None
        if facts is not None and isinstance(
            facts.get("is_final_deliverable"), bool
        ):
            is_final = bool(facts["is_final_deliverable"])
        if facts is not None and not isinstance(
            facts.get("is_final_deliverable"), bool
        ):
            self._note_gap(
                "deliverable_unknown", event_id=event.event_id
            )
        raw_noop_proof = (
            facts.get("noop_write_proof") if facts is not None else None
        )
        noop_write_proof = (
            dict(raw_noop_proof)
            if isinstance(raw_noop_proof, Mapping)
            else None
        )
        raw_infeasible = (
            facts.get("infeasible_edit_proof") if facts is not None else None
        )
        decision = self._governor.handle_pre_tool_call(
            turn_id=turn,
            attempt_id=attempt,
            call=call,
            event=event,
            tool_name=tool_name,
            tool_input=dict(tool_input) if tool_input is not None else None,
            cwd=cwd,
            is_final_deliverable=is_final,
            pre_proof=pre_proof,
            pre_proof_resolver=pre_proof_resolver,
            path_platform=self.path_platform,
            noop_write_proof=noop_write_proof,
            infeasible_edit_proof=(
                dict(raw_infeasible) if isinstance(raw_infeasible, Mapping) else None
            ),
        )
        self._register_decisions([decision], turn=turn, attempt=attempt)
        return decision


    # -- post --------------------------------------------------------------

    def post(
        self,
        *,
        turn: str,
        event: ReplayEvent,
        facts: Facts | None,
    ) -> list[GovernanceDecision]:
        """Observe one real result and settle its proof."""

        if not isinstance(event, ReplayEvent):
            raise ValueError("invalid_event")
        if event.trace_id != self.session_id:
            raise ValueError("foreign_session")
        facts_map = facts if isinstance(facts, Mapping) else None
        digest = _digest(
            {
                "op": "post",
                "turn": turn,
                "event": event.event_id,
                "status": event.status,
                "call": event.call_id,
                "result": event.result_status,
            }
        )
        event_id = f"post:{event.event_id}"
        return self._dispatch_decisions(
            event_id=event_id,
            digest=digest,
            stage="post",
            compute=lambda: self._compute_post(
                turn=turn, event=event, facts=facts_map
            ),
        )

    def _attempt_for_event(
        self, turn: str, event: ReplayEvent, facts: Facts | None
    ) -> str | None:
        if facts is not None:
            trusted = facts.get("attempt")
            if isinstance(trusted, str) and trusted in self._attempt_set:
                return trusted
        original = event.original_call_id
        if isinstance(original, str) and original in self._attempt_set:
            return original
        if event.call_id:
            return self._attempts.get((turn, event.call_id))
        return None

    @staticmethod
    def _mutated_paths(facts: Facts | None) -> tuple[str, ...] | None:
        if facts is None or "mutated_paths" not in facts:
            return None
        value = facts.get("mutated_paths")
        if value is None:
            return None
        if isinstance(value, str):
            return (value,)
        if isinstance(value, Sequence) and not isinstance(
            value, (str, bytes, bytearray)
        ):
            items = tuple(
                item for item in value if isinstance(item, str) and item
            )
            return items
        return None

    def _compute_post(
        self, *, turn: str, event: ReplayEvent, facts: Facts | None
    ) -> list[GovernanceDecision]:
        attempt = self._attempt_for_event(turn, event, facts)
        if attempt is None:
            self._note_gap(
                "attempt_unobservable", event_id=event.event_id
            )
        if self.path_platform is None:
            self._note_gap("platform_unknown", event_id=event.event_id)
        start_evidence = (
            _text(facts.get("start_evidence_id"))
            if facts is not None
            else None
        )
        if attempt is not None and start_evidence is not None:
            self._governor.observe_start(
                attempt_id=attempt, evidence_id=start_evidence
            )
        mutated_paths = self._mutated_paths(facts)
        call_succeeded = bool(
            facts is not None and facts.get("call_succeeded") is True
        )
        if facts is not None and (
            facts.get("unstarted") is True or facts.get("denied") is True
        ):
            call_succeeded = False
        tool_name = (
            _text(event.tool_name_raw)
            or (
                _text(facts.get("tool_name"))
                if facts is not None
                else None
            )
        )
        tool_input = (
            _mapping(event.arguments)
            or (
                _mapping(facts.get("tool_input"))
                if facts is not None
                else None
            )
        )
        cwd = _text(event.cwd) or (
            _text(facts.get("cwd")) if facts is not None else None
        )
        proof_facts = dict(facts) if facts is not None else None
        decisions = self._governor.handle_post_tool_result(
            turn_id=turn,
            event=event,
            mutated_paths=mutated_paths,
            call_succeeded=call_succeeded,
            tool_name=tool_name,
            tool_input=dict(tool_input) if tool_input is not None else None,
            cwd=cwd,
            path_platform=self.path_platform,
            proof_facts=proof_facts,
        )
        self._register_decisions(decisions, turn=turn, attempt=attempt)
        return list(decisions)


    # -- boundaries --------------------------------------------------------

    @staticmethod
    def _visible_text(event: ReplayEvent) -> str | None:
        return _text(event.visible_text) or _text(event.content)

    def _visible_user(self, event: ReplayEvent) -> bool:
        if event.role != "user" or event.origin not in _USER_ORIGINS:
            return False
        if event.kind in _TOOL_KINDS:
            return False
        return self._visible_text(event) is not None

    def _visible_reply(self, event: ReplayEvent) -> bool:
        if event.role not in _REPLY_ROLES:
            return False
        if event.origin not in _REPLY_ORIGINS:
            return False
        if event.kind in _NON_REPLY_KINDS:
            return False
        source = event.source_ref if isinstance(event.source_ref, Mapping) else {}
        if source.get("synthetic") is True:
            return False
        if str(source.get("kind") or "").casefold() in _SYNTHETIC_REFS:
            return False
        return self._visible_text(event) is not None

    def boundary(
        self,
        *,
        turn: str,
        kind: Literal["user", "reply", "reset", "turn_end"],
        event: ReplayEvent | None = None,
    ) -> list[GovernanceDecision]:
        """Observe one visible boundary event exactly once.

        Only a real human user event and a completed compaction call the
        lifecycle hook.  Only a visible assistant body becomes a reply; tool
        output, stream fragments, reasoning and synthetic reminders never do.
        """

        if not isinstance(turn, str) or not turn:
            raise ValueError("invalid_turn")
        if kind not in {"user", "reply", "reset", "turn_end"}:
            raise ValueError("invalid_boundary_kind")
        if kind == "turn_end":
            self._expire_turn(turn)
            if turn in self._seen_turn_end:
                return []
            decisions = self._dispatch_decisions(
                event_id=f"turn_end:{turn}",
                digest=_digest({"op": "turn_end", "turn": turn}),
                stage="turn_end",
                compute=lambda: self._compute_turn_end(turn),
            )
            self._seen_turn_end.add(turn)
            return decisions

        if not isinstance(event, ReplayEvent):
            raise ValueError("invalid_event")
        if event.trace_id != self.session_id:
            raise ValueError("foreign_session")

        if kind == "user":
            if not self._visible_user(event):
                self._note_gap(
                    "unobservable_user", event_id=event.event_id
                )
                return []
            return self._dispatch_decisions(
                event_id=f"user:{event.event_id}",
                digest=_digest({"op": "user", "event": event.event_id}),
                stage="user",
                compute=lambda: self._compute_lifecycle(event),
            )

        if kind == "reset":
            if event.kind not in _LIFECYCLE_KINDS:
                self._note_gap(
                    "unobservable_lifecycle", event_id=event.event_id
                )
                return []
            return self._dispatch_decisions(
                event_id=f"reset:{event.event_id}",
                digest=_digest({"op": "reset", "event": event.event_id}),
                stage="reset",
                compute=lambda: self._compute_lifecycle(event),
            )

        # kind == "reply"
        if not self._visible_reply(event):
            self._note_gap(
                "unobservable_reply", event_id=event.event_id
            )
            return []
        message_id = self._message_id(event)
        if (turn, message_id) in self._seen_replies:
            return []
        event_id = f"reply:{turn}:{message_id}"
        decisions = self._dispatch_decisions(
            event_id=event_id,
            digest=_digest(
                {
                    "op": "reply",
                    "turn": turn,
                    "message_id": message_id,
                    "event": event.event_id,
                }
            ),
            stage="reply",
            compute=lambda: self._compute_reply(
                turn=turn, event=event, message_id=message_id
            ),
        )
        self._seen_replies.add((turn, message_id))
        return decisions

    def _compute_lifecycle(
        self, event: ReplayEvent
    ) -> list[GovernanceDecision]:
        self._governor.handle_lifecycle_event(event)
        return []

    def _compute_reply(
        self, *, turn: str, event: ReplayEvent, message_id: str
    ) -> list[GovernanceDecision]:
        unit_id = self._unit_id(turn, message_id)
        self.detection_session.bind_reply(event.event_id, unit_id)
        decisions = self._governor.handle_assistant_reply(
            turn_id=turn, event=event
        )
        self._register_decisions(decisions, turn=turn, attempt=None)
        return list(decisions)

    def _compute_turn_end(self, turn: str) -> list[GovernanceDecision]:
        self._expire_turn(turn)
        decisions = self._governor.handle_turn_end(turn_id=turn)
        self._register_decisions(decisions, turn=turn, attempt=None)
        return list(decisions)


    # -- delivery ----------------------------------------------------------

    def _register_decisions(
        self,
        decisions: Sequence[GovernanceDecision],
        *,
        turn: str | None,
        attempt: str | None,
    ) -> None:
        for decision in decisions:
            payload = decision.payload
            if payload is None:
                continue
            self._issued.add(payload.delivery_id)
            self._delivery_meta[payload.delivery_id] = {
                "turn": turn,
                "attempt": attempt,
                "revision": payload.policy_revision,
            }
            supersedes = decision.audit.supersedes
            if isinstance(supersedes, str) and supersedes:
                self._expire_delivery(supersedes)
            if turn is not None and attempt is not None:
                active_key = (turn, attempt)
                previous = self._active_delivery.get(active_key)
                if previous is not None and previous != payload.delivery_id:
                    self._expire_delivery(previous)
                self._active_delivery[active_key] = payload.delivery_id

    def _expire_delivery(self, delivery_id: str) -> None:
        if delivery_id in self._queued:
            self._queued.pop(delivery_id, None)
            self._expired.add(delivery_id)

    def _expire_turn(self, turn: str) -> None:
        for delivery_id, meta in list(self._queued.items()):
            if meta.get("turn") == turn:
                self._queued.pop(delivery_id, None)
                self._expired.add(delivery_id)

    def queue_once(self, decision: GovernanceDecision) -> bool:
        """Rent one non-empty reminder for exactly one writable entry point.

        The queue never re-sends an unconfirmed rental and never resurrects a
        candidate from an older policy revision.  Taking a candidate is only
        a lease: delivery is proven later by ``ack``.
        """

        payload = decision.payload
        if payload is None:
            return False
        if payload.action not in _DELIVERY_ACTIONS:
            return False
        if _text(payload.message) is None:
            return False
        delivery_id = payload.delivery_id
        if (
            delivery_id in self._queued
            or delivery_id in self._consumed
            or delivery_id in self._expired
        ):
            return False
        meta = self._delivery_meta.get(delivery_id)
        if meta is None:
            return False
        if meta.get("revision") != self.revision:
            self._expire_delivery(delivery_id)
            return False
        if payload.policy_revision != self.revision:
            self._expire_delivery(delivery_id)
            return False
        self._queued[delivery_id] = dict(meta)
        return True

    def ack(
        self,
        delivery_id: str,
        *,
        stage: str,
        evidence_id: str,
    ) -> bool:
        """Record one independent delivery receipt for this session's scope."""

        if not isinstance(delivery_id, str) or not delivery_id:
            return False
        if stage not in _RECEIPT_STAGES:
            return False
        if _text(evidence_id) is None:
            return False
        if delivery_id not in self._issued:
            self._note_gap(
                "ack_unknown_delivery", delivery_id=delivery_id
            )
            return False
        try:
            fresh = self._transaction.ack(
                delivery_id=delivery_id,
                stage=stage,
                evidence_id=evidence_id,
            )
        except TransactionConflict:
            # Forward conflicting receipt evidence to Governor so _mark_conflict
            # retires the balance ticket instead of leaving stale retry eligibility.
            self._governor.ack(
                delivery_id, stage=stage, evidence_id=evidence_id
            )
            return False
        if not fresh:
            return False
        accepted = self._governor.ack(
            delivery_id, stage=stage, evidence_id=evidence_id
        )
        if accepted:
            if stage == "written":
                self._queued.pop(delivery_id, None)
                self._consumed.add(delivery_id)
        return accepted

    # -- finalize ----------------------------------------------------------

    def finish(
        self,
        *,
        pricing: object | None = None,
        provider: object | None = None,
        mode: str | None = None,
        summarize_usage: bool | None = None,
    ) -> tuple[FinalizeResult, TrajectorySummary | None]:
        """Finalize this actor exactly once.

        ``summarize_usage=False`` finalizes detection and syncs this actor's
        timings but skips the shared-ledger summary, returning
        ``(result, None)``.  ``summarize_usage=None`` keeps the caller's
        configured default: a runner-owned session (``defer_summary=True``)
        skips the report at daily session-end, while a direct or legacy
        session keeps summarizing.  An explicit ``True`` still forces the
        report for callers that need it.

        A later normal call reuses the same detection result and, when the
        report was deferred, builds it from the ledger once and caches it.  A
        normal call before a deferred one keeps its cached report untouched;
        the deferred call only hides it from its own return value.
        """

        if summarize_usage is None:
            summarize = not self._defer_summary
        else:
            summarize = summarize_usage

        if self._final_result is None:
            self._finalize_calls += 1
            result, summary = self._governor.finalize(
                pricing=pricing,
                provider=provider,
                mode=mode,
                summarize_usage=summarize,
            )
            self._final_result = result
            if summarize:
                self._final_summary = summary
                self._summary_ready = True
        elif summarize and not self._summary_ready:
            # Detection already finalized and timings were synced by the
            # deferred call, so only the ledger report is outstanding.
            self._final_summary = self._governor.summarize(pricing=pricing)
            self._summary_ready = True

        if not summarize:
            return self._final_result, None
        return self._final_result, self._final_summary


def open_session(
    binding: Binding,
    context: DirectGraphContext,
    *,
    policy_config: OnlinePolicyConfig | None = None,
) -> NativeSession:
    """Build the one governor of one session, with the ledger sink installed.

    ``build_governor`` runs exactly once per call; the runner caches sessions
    by ``SessionKey`` so a session is never rebuilt for another dispatch.
    """

    arm, scope = _validate_binding(binding)
    if not isinstance(context, DirectGraphContext):
        raise ValueError("invalid_context")
    semantic = binding.semantic
    if semantic is not None:
        semantic = dataclasses.replace(
            semantic, emit=bind_sink(binding)
        )
    effective_policy = (
        policy_config if policy_config is not None else binding.policy_config
    )
    governor = build_governor(
        scope=scope,
        arm=arm,
        context=context,
        capabilities=frozenset(binding.capabilities or ()),
        semantic=semantic,
        ledger=binding.ledger,
        audit_path=binding.audit_path,
        policy_config=effective_policy,
    )
    return NativeSession(
        binding=binding,
        governor=governor,
        arm=arm,
        transaction=MemoryTransaction(),
    )
