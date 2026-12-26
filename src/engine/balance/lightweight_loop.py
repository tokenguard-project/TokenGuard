"""Lightweight 3-step anti-false-positive loop around a balance deny.

The balance front stage decides *whether* a call looks redundant.  This module
only decides what to do with that verdict at the moment a call is about to be
blocked, without ever writing a false-positive label:

1. a final deliverable is allowed outright (the R1 gate);
2. the first denial is normal and carries a concise reason;
3. a repeated identical action gets one correction message, still blocked;
4. after two *delivered* denials the same action is allowed, and the decision
   keeps ``is_false_positive=None`` for a separate ground-truth pass to fill.

Two rules keep the counter honest.  A deny that was never written to the
conversation is not proof that the model persisted, so only
:meth:`LightweightBalanceLoop.confirm_deny_delivered` advances the counter
(P0-6).  And an unmanaged host has no process topology, so its in-flight
cancels degrade instead of pretending an empty child-process set was proven
(P2-2); :class:`UnmanagedTopologyProvider` is the explicit default.

The state is keyed by ``(session_id, turn_id, policy_revision)``: a new turn or
policy revision starts a fresh chain.  A workspace mutation invalidates the
Read/Search windows for the paths it touched, because a denial that was
persistent before a write may be legitimate afterwards (P1-5).
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from dataclasses import dataclass, field
from enum import Enum
from types import MappingProxyType
from typing import Mapping, Protocol

from src.engine.balance.followup import (
    Platform,
    ToolActionIdentity,
    generic_tool_identity,
    same_tool_action,
    tool_path_key,
)
from src.engine.balance.online_proof import ProofIndex, Scope
from src.engine.balance.safety import (
    CandidateContract,
    SafetyDecision,
    SafetyState,
    evaluate_safety_rules,
)

_FIELD_SEP = "\x1f"
_PATH_OPERATIONS = frozenset({"file_read", "search"})
# The four R2 attributes must each name a real fact source for a cancel.
_TOPOLOGY_PROOF_ATTRIBUTES = ("F1", "F2", "F4", "C1")
# A monotonic-clock snapshot must be short-lived; a wider window cannot come
# from the same running process and is treated as a clock-domain mismatch.
_MAX_TOPOLOGY_WINDOW_SECONDS = 300.0


@dataclass(frozen=True)
class TopologyProof:
    """One immutable, atomically verifiable single-target topology snapshot.

    The acquiring side (``get_process_facts``) fills every field; only an
    authenticated runner may later re-verify the exact same snapshot with
    :meth:`TopologyFactProvider.verify_current`.  The *contract* and *state*
    carry the pure safety facts, and *sources* names the real origin of each
    R2 attribute so a fabricated or self-reported ``unknown`` cannot pass.
    """

    session_id: str
    call_id: str
    handle_id: str
    owner_id: str
    generation: int
    create_time: float
    revision: int
    observed_at: float
    expires_at: float
    complete: bool
    contract: CandidateContract
    state: SafetyState
    sources: Mapping[str, str]

    def __post_init__(self) -> None:
        if isinstance(self.sources, Mapping):
            object.__setattr__(
                self, "sources", MappingProxyType(dict(self.sources))
            )


class TopologyFactProvider(Protocol):
    """Managed process facts for one in-flight call.

    ``get_process_facts`` is the acquiring side.  ``verify_current`` is only
    implemented by an authenticated runner: it re-checks host, actor, owner,
    generation, handle, create time, version and still-running state on the
    same snapshot.  The default implementation is False.
    """

    def get_process_facts(
        self,
        session_id: str,
        call_id: str,
    ) -> TopologyProof | None: ...

    def verify_current(self, proof: TopologyProof) -> bool: ...


class UnmanagedTopologyProvider:
    """P2-2 default: an unmanaged host never proves an empty process set."""

    def get_process_facts(
        self,
        session_id: str,
        call_id: str,
    ) -> TopologyProof | None:
        return None

    def verify_current(self, proof: TopologyProof) -> bool:
        return False


class BalanceDecisionKind(str, Enum):
    """What the loop tells the carrier to do with the pending block."""

    BLOCK_FIRST = "block_first"
    BLOCK_SECOND_WITH_CORRECTION = "block_second_with_correction"
    ALLOW_ON_PERSISTENCE = "allow_on_persistence"
    ALLOW_BY_DELIVERABLE_GATE = "allow_by_deliverable_gate"
    ALLOW_BY_TOPOLOGY_UNKNOWN = "allow_by_topology_unknown"
    ALLOW_WITH_TOPOLOGY_PROOF = "allow_with_topology_proof"
    ALLOW_BY_ATTEMPT_CONFLICT = "allow_by_attempt_conflict"
    ALLOW_BY_UNPROVEN_GATE = "allow_by_unproven_gate"
    PASSTHROUGH_BLOCK = "passthrough_block"


_BLOCK_KINDS = frozenset(
    {
        BalanceDecisionKind.BLOCK_FIRST,
        BalanceDecisionKind.BLOCK_SECOND_WITH_CORRECTION,
    }
)


@dataclass(frozen=True)
class BalanceDecision:
    """One decision.  ``is_false_positive`` is never set by this loop."""

    decision: BalanceDecisionKind
    allow_execution: bool
    persistence_count: int
    linked_first_delivery_id: str | None
    is_false_positive: bool | None
    guidance_message: str | None
    reason: str


@dataclass
class _Counter:
    """One persistence chain, either for a real identity or an exact fallback."""

    identity: ToolActionIdentity | None
    fallback_key: str | None
    count: int = 0
    delivery_ids: list[str] = field(default_factory=list)
    first_delivery_id: str | None = None
    generation: int = 0
    platform: Platform | None = None
    # The one delivery ticket allowed to advance this generation/level (BA04).
    pending_delivery_id: str | None = None
    # The dependency target this chain was reviewed against (C23).  A
    # workspace write only resets chains whose proven target expired.
    target: str | None = None
    # The generation already reset by a matching success (C23/C24).
    last_success_generation: int = -1
    # E.2 must also recognize siblings of blocks that never received a ticket.
    seen_decision_batch_ids: set[str] = field(default_factory=set)
    seen_model_decision_ids: set[str] = field(default_factory=set)
    last_confirmed_model_decision_id: str | None = None
    last_confirmed_decision_batch_id: str | None = None
    last_blocked_model_decision_id: str | None = None
    last_blocked_decision_batch_id: str | None = None
    # V30 P0-1/P0-2: isolate counters by denial source, constraint identity,
    # and retry-release eligibility, and track single-release consumption.
    denial_source: str | None = None
    constraint_id: str | None = None
    allow_explicit_constraint_retry_release: bool = False
    released_once: bool = False
    # Plugin-mode (stage="written") denial tracking kept strictly separate
    # from full model_visible confirmation (`count`, `delivery_ids`,
    # `first_delivery_id`).
    written_deny_count: int = 0
    written_deny_attempt_ids: set[str] = field(default_factory=set)
    written_deny_delivery_ids: list[str] = field(default_factory=list)
    written_first_delivery_id: str | None = None

    def record_block(self, decision_id: str | None, batch_id: str | None) -> None:
        if decision_id is not None:
            self.seen_model_decision_ids.add(decision_id)
            self.last_blocked_model_decision_id = decision_id
        if batch_id is not None:
            self.seen_decision_batch_ids.add(batch_id)
        # None records an unknown batch so later full-receipt retries fail closed.
        self.last_blocked_decision_batch_id = batch_id

    def reset(self) -> None:
        self.count = 0
        self.delivery_ids.clear()
        self.first_delivery_id = None
        self.pending_delivery_id = None
        self.last_confirmed_model_decision_id = None
        self.last_confirmed_decision_batch_id = None
        self.last_blocked_model_decision_id = None
        self.last_blocked_decision_batch_id = None
        self.seen_decision_batch_ids.clear()
        self.seen_model_decision_ids.clear()
        self.written_deny_count = 0
        self.written_deny_attempt_ids.clear()
        self.written_deny_delivery_ids.clear()
        self.written_first_delivery_id = None
        self.generation += 1


@dataclass
class _Attempt:
    decision: BalanceDecision
    counter: _Counter
    generation: int
    delivered: bool = False
    request_hash: str = ""
    expected_count: int = 0
    delivery_id: str | None = None
    succeeded: bool = False
    model_decision_id: str | None = None
    decision_batch_id: str | None = None


@dataclass
class _Ticket:
    """One delivery bound to one attempt, level and counting generation.

    A ticket is the only thing that may advance a persistence level: receipts
    for a delivery that was never bound, whose window closed, whose generation
    was invalidated, or whose level already advanced are rejected (BA04).
    """

    delivery_id: str
    session_id: str
    turn_id: str
    policy_revision: str
    attempt_id: str
    counter: _Counter
    generation: int
    expected_count: int
    state: str = "pending"
    written_confirmed: bool = False


@dataclass
class _Window:
    session_id: str
    turn_id: str
    policy_revision: str
    counters: list[_Counter] = field(default_factory=list)
    attempts: dict[str, _Attempt] = field(default_factory=dict)
    mutated_paths: set[str] = field(default_factory=set)
    released_e2_keys: set[tuple[str | None, str | None]] = field(default_factory=set)
    seen_decision_batch_ids: set[str] = field(default_factory=set)
    seen_model_decision_ids: set[str] = field(default_factory=set)

    def record_decision(self, decision_id: str | None, batch_id: str | None) -> None:
        if batch_id is not None:
            self.seen_decision_batch_ids.add(batch_id)
        if decision_id is not None:
            self.seen_model_decision_ids.add(decision_id)


def _normalize_decision_id(value: str | None) -> str | None:
    return (value.strip() or None) if isinstance(value, str) else None


def _canonical_input(value: object) -> str:
    try:
        return json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            default=repr,
        )
    except (TypeError, ValueError):
        return repr(value)


def _request_hash(
    tool_name: str,
    tool_input: Mapping[str, object] | None,
    cwd: str | None,
    is_final_deliverable: bool,
    path_platform: Platform | None,
    explicit_constraint_violation: bool = False,
    explicit_constraint_proof_valid: bool | None = None,
    retry_release_rule: str = "legacy_third_attempt",
    persistence_limit: int = 3,
    model_decision_id: str | None = None,
    decision_batch_id: str | None = None,
    allow_explicit_constraint_retry_release: bool = False,
    allow_plugin_written_retry_release: bool = False,
    constraint_id: str | None = None,
    denial_source: str | None = None,
) -> str:
    """Canonical request content for one attempt's serial-region lookup.

    Two requests that share an attempt id but differ in any decision-relevant
    field are not the same request; the second must never reuse the first's
    verdict or guidance (BA04).
    """
    payload = {
        "tool_name": tool_name,
        "tool_input": tool_input,
        "cwd": cwd,
        "final_deliverable": is_final_deliverable,
        "explicit_constraint_violation": bool(explicit_constraint_violation),
        "explicit_constraint_proof_valid": explicit_constraint_proof_valid,
        "retry_release_rule": retry_release_rule,
        "persistence_limit": persistence_limit,
        "model_decision_id": model_decision_id,
        "decision_batch_id": decision_batch_id,
        "allow_explicit_constraint_retry_release": bool(
            allow_explicit_constraint_retry_release
        ),
        "allow_plugin_written_retry_release": bool(
            allow_plugin_written_retry_release
        ),
        "constraint_id": constraint_id,
        "denial_source": denial_source,
        "path_platform": (
            path_platform.strip().casefold()
            if isinstance(path_platform, str)
            else ""
        ),
    }
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=repr,
    )
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _unknown_fallback_key(
    tool_name: str,
    tool_input: Mapping[str, object] | None,
    cwd: str | None,
    path_platform: Platform | None = None,
) -> str:
    """Merge only exactly identical unidentifiable calls, never similar ones.

    The platform is part of "identical": an unknown platform must not let the
    same spelling prove reuse under another host's path rules.
    """
    payload = _canonical_input(tool_input)
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    cwd_key = tool_path_key(cwd, path_platform=path_platform) if cwd else ""
    platform_key = (
        path_platform.strip().casefold()
        if isinstance(path_platform, str)
        else ""
    )
    return (
        f"unknown{_FIELD_SEP}{tool_name}{_FIELD_SEP}{platform_key}"
        f"{_FIELD_SEP}{cwd_key}{_FIELD_SEP}{digest}"
    )


def _identity_path_key(identity: ToolActionIdentity) -> str | None:
    """The path field of a read/search canonical key (see ``followup``)."""
    parts = identity.canonical_key.split(_FIELD_SEP)
    if len(parts) >= 2 and parts[1]:
        return parts[1]
    return None


def _mutation_invalidates(
    operation: str,
    path_key: str,
    mutated_paths: set[str],
) -> bool:
    if operation == "file_read":
        return path_key in mutated_paths
    root = path_key.rstrip("/")
    prefix = root + "/"
    return any(
        mutated == path_key or mutated.startswith(prefix)
        for mutated in mutated_paths
    )


def _counter_mutation_invalidates(
    identity: ToolActionIdentity,
    path_key: str,
    raw_paths: tuple[object, ...],
    cwd: str | None,
    path_platform: Platform | None,
) -> bool:
    """Match a raw mutation path against one counter's proven resource.

    Absolute paths ignore *cwd*.  Relative paths are anchored to the caller's
    cwd when supplied, otherwise to the counter's own launch directory, so the
    same path spelling in the same cwd names the same resource.  Unprovable
    paths abstain instead of guessing.
    """
    base = cwd
    if base is not None:
        base = tool_path_key(base, path_platform=path_platform) or None
    if base is None:
        base = identity.cwd
    mutated: set[str] = set()
    for raw in raw_paths:
        if not isinstance(raw, str) or not raw.strip():
            continue
        key = tool_path_key(raw, cwd=base, path_platform=path_platform)
        if key:
            mutated.add(key)
    if not mutated:
        return False
    return _mutation_invalidates(identity.operation, path_key, mutated)


class LightweightBalanceLoop:
    """Stateful pre-block gate for the balance front stage."""

    def __init__(self, proof_index: ProofIndex | None = None) -> None:
        self._windows: dict[str, _Window] = {}
        # delivery_id -> the single ticket it may ever advance.
        self._tickets: dict[str, _Ticket] = {}
        # C23: dependency-aware invalidation.  A caller may inject the index
        # that owns this scope's graph; otherwise one index is built per
        # session, so a synthetic unit loop still works without a host.
        self._proof_index = proof_index
        self._indexes: dict[str, ProofIndex] = {}

    def _index_for(self, session_id: str) -> ProofIndex:
        if self._proof_index is not None:
            return self._proof_index
        index = self._indexes.get(session_id)
        if index is None:
            index = ProofIndex(
                Scope(
                    host="",
                    run="",
                    session=session_id,
                    actor="",
                    generation=0,
                )
            )
            self._indexes[session_id] = index
        return index

    def _window_for(
        self,
        session_id: str,
        turn_id: str,
        policy_revision: str,
    ) -> _Window:
        window = self._windows.get(session_id)
        if (
            window is None
            or window.turn_id != turn_id
            or window.policy_revision != policy_revision
        ):
            window = _Window(
                session_id=session_id,
                turn_id=turn_id,
                policy_revision=policy_revision,
            )
            self._windows[session_id] = window
        return window

    def observe_turn_decision(
        self,
        session_id: str,
        turn_id: str,
        policy_revision: str,
        *,
        model_decision_id: str | None = None,
        decision_batch_id: str | None = None,
    ) -> None:
        """Record decisions for tool calls that bypass the pre-block gate."""
        window = self._window_for(session_id, turn_id, policy_revision)
        window.record_decision(
            _normalize_decision_id(model_decision_id),
            _normalize_decision_id(decision_batch_id),
        )

    def _find_counter(
        self,
        window: _Window,
        identity: ToolActionIdentity | None,
        fallback_key: str | None,
        *,
        denial_source: str | None = None,
        constraint_id: str | None = None,
        allow_explicit_constraint_retry_release: bool = False,
    ) -> _Counter | None:
        for counter in window.counters:
            if (
                counter.denial_source != denial_source
                or counter.constraint_id != constraint_id
                or counter.allow_explicit_constraint_retry_release
                != allow_explicit_constraint_retry_release
            ):
                continue
            if identity is not None:
                if same_tool_action(counter.identity, identity):
                    return counter
            elif counter.identity is None and counter.fallback_key == fallback_key:
                return counter
        return None

    def evaluate_pre_block(
        self,
        *,
        session_id: str,
        turn_id: str,
        attempt_id: str,
        policy_revision: str,
        tool_name: str,
        tool_input: Mapping[str, object] | None,
        cwd: str | None,
        is_final_deliverable: bool | None = False,
        delivered_previous_deny: bool = True,
        balance_enabled: bool = True,
        path_platform: Platform | None = None,
        explicit_constraint_violation: bool = False,
        explicit_constraint_proof_valid: bool | None = None,
        retry_release_rule: str | Enum | None = None,
        persistence_limit: int | None = None,
        model_decision_id: str | None = None,
        decision_batch_id: str | None = None,
        prior_deny_written_unexecuted: bool | None = None,
        allow_explicit_constraint_retry_release: bool = False,
        constraint_id: str | None = None,
        denial_source: str | None = None,
        allow_plugin_written_retry_release: bool = False,
    ) -> BalanceDecision:
        """Decide whether the pending deny for *attempt_id* blocks or yields.

        *delivered_previous_deny* is the caller's assertion that the previous
        guidance actually reached the conversation.  When it is false the
        accumulated chain is discarded, so an unwritten deny can never count
        toward persistence.  The ledger from
        :meth:`confirm_deny_delivered` remains the authoritative source.

        An ``is_final_deliverable`` of ``None`` is the common gate's unproven
        state, not a "not final" verdict: the method withdraws its restriction
        without touching any counter.  Both the balance-enabled and the
        ablation arm exit the same way before an explicit answer exists.
        """
        raw_rule = (
            retry_release_rule.value
            if isinstance(retry_release_rule, Enum)
            else retry_release_rule
        )
        effective_rule = (
            str(raw_rule)
            if isinstance(raw_rule, str) and raw_rule
            else "legacy_third_attempt"
        )
        effective_limit = (
            int(persistence_limit)
            if isinstance(persistence_limit, int)
            and not isinstance(persistence_limit, bool)
            else (2 if effective_rule == "first_genuine_retry" else 3)
        )
        verified_explicit_constraint = bool(explicit_constraint_violation) and (
            explicit_constraint_proof_valid is not False
        )
        allow_e2_release = bool(allow_explicit_constraint_retry_release)
        allow_plugin_written_release = bool(allow_plugin_written_retry_release)
        norm_constraint_id = (
            constraint_id.strip()
            if isinstance(constraint_id, str) and constraint_id.strip()
            else None
        )
        norm_denial_source = (
            denial_source.strip().casefold()
            if isinstance(denial_source, str) and denial_source.strip()
            else None
        )
        effective_denial_source = (
            norm_denial_source
            if norm_denial_source is not None
            else ("explicit_constraint" if verified_explicit_constraint else None)
        )
        norm_decision_id = _normalize_decision_id(model_decision_id)
        norm_batch_id = _normalize_decision_id(decision_batch_id)

        gate_decision = None
        if is_final_deliverable is None:
            gate_decision = BalanceDecision(
                decision=BalanceDecisionKind.ALLOW_BY_UNPROVEN_GATE,
                allow_execution=True,
                persistence_count=0,
                linked_first_delivery_id=None,
                is_false_positive=None,
                guidance_message=None,
                reason=(
                    "final-deliverable status is unproven; common gate fails "
                    "closed"
                ),
            )
        elif is_final_deliverable:
            gate_decision = BalanceDecision(
                decision=BalanceDecisionKind.ALLOW_BY_DELIVERABLE_GATE,
                allow_execution=True,
                persistence_count=0,
                linked_first_delivery_id=None,
                is_false_positive=None,
                guidance_message=None,
                reason="the call produces a final deliverable",
            )
        elif not balance_enabled:
            gate_decision = BalanceDecision(
                decision=BalanceDecisionKind.PASSTHROUGH_BLOCK,
                allow_execution=False,
                persistence_count=0,
                linked_first_delivery_id=None,
                is_false_positive=None,
                guidance_message=None,
                reason="balance correction is disabled; the original block stands",
            )
        if gate_decision is not None:
            if balance_enabled and (
                norm_decision_id is not None or norm_batch_id is not None
            ):
                window = self._window_for(session_id, turn_id, policy_revision)
                window.record_decision(norm_decision_id, norm_batch_id)
            return gate_decision

        window = self._window_for(session_id, turn_id, policy_revision)
        identity = generic_tool_identity(
            tool_name, tool_input, cwd=cwd, path_platform=path_platform
        )
        request_hash = _request_hash(
            tool_name,
            tool_input,
            cwd,
            is_final_deliverable,
            path_platform,
            explicit_constraint_violation=explicit_constraint_violation,
            explicit_constraint_proof_valid=explicit_constraint_proof_valid,
            retry_release_rule=effective_rule,
            persistence_limit=effective_limit,
            model_decision_id=norm_decision_id,
            decision_batch_id=norm_batch_id,
            allow_explicit_constraint_retry_release=allow_e2_release,
            allow_plugin_written_retry_release=allow_plugin_written_release,
            constraint_id=norm_constraint_id,
            denial_source=effective_denial_source,
        )
        existing = window.attempts.get(attempt_id)
        if existing is not None and existing.request_hash == request_hash:
            window.record_decision(norm_decision_id, norm_batch_id)
            return existing.decision
        if existing is not None and not verified_explicit_constraint:
            # The same attempt id now names a different request.  Never reuse
            # the old verdict or its guidance; allow this conflicting retry.
            decision = BalanceDecision(
                decision=BalanceDecisionKind.ALLOW_BY_ATTEMPT_CONFLICT,
                allow_execution=True,
                persistence_count=0,
                linked_first_delivery_id=None,
                is_false_positive=None,
                guidance_message=None,
                reason="attempt_conflict",
            )
            window.record_decision(norm_decision_id, norm_batch_id)
            return decision

        fallback_key = (
            _unknown_fallback_key(
                tool_name, tool_input, cwd, path_platform=path_platform
            )
            if identity is None
            else None
        )
        counter = self._find_counter(
            window,
            identity,
            fallback_key,
            denial_source=effective_denial_source,
            constraint_id=norm_constraint_id,
            allow_explicit_constraint_retry_release=allow_e2_release,
        )
        if counter is None:
            counter = _Counter(
                identity=identity,
                fallback_key=fallback_key,
                platform=path_platform,
                denial_source=effective_denial_source,
                constraint_id=norm_constraint_id,
                allow_explicit_constraint_retry_release=allow_e2_release,
            )
            window.counters.append(counter)

        if existing is not None:
            # Preserve the original attempt while recording the conflicting deny
            # against the action and constraint of the new request.
            decision = BalanceDecision(
                decision=BalanceDecisionKind.BLOCK_SECOND_WITH_CORRECTION,
                allow_execution=False,
                persistence_count=max(1, existing.expected_count),
                linked_first_delivery_id=(
                    existing.counter.first_delivery_id
                    or existing.counter.written_first_delivery_id
                ),
                is_false_positive=None,
                guidance_message=(
                    "Blocked by policy, not an environment failure: this action "
                    "conflicts with an explicit user constraint and is exempt "
                    "from retry auto-release."
                ),
                reason="explicit_constraint_violation_exempt_from_attempt_conflict",
            )
            counter.record_block(norm_decision_id, norm_batch_id)
            window.record_decision(norm_decision_id, norm_batch_id)
            return decision

        if not delivered_previous_deny and (
            counter.count > 0 or counter.written_deny_count > 0
        ):
            counter.reset()

        persistence_count = counter.count + 1
        expected_count = counter.count + 1
        # Anonymous constraints are scoped to the action counter. The window
        # retains that counter across resets, so its identity stays stable.
        action_key = (
            counter.identity.canonical_key
            if counter.identity is not None
            else counter.fallback_key
        )
        e2_release_key = (effective_denial_source, norm_constraint_id or action_key)
        e2_release_consumed = (
            counter.released_once or e2_release_key in window.released_e2_keys
        )
        e2_ids_are_new = (
            norm_batch_id not in counter.seen_decision_batch_ids
            and norm_decision_id not in counter.seen_model_decision_ids
            and norm_batch_id not in window.seen_decision_batch_ids
            and norm_decision_id not in window.seen_model_decision_ids
        )
        e2_plugin_written_eligible = (
            verified_explicit_constraint
            and allow_e2_release
            and allow_plugin_written_release
            and effective_rule == "first_genuine_retry"
            and effective_limit == 2
            and counter.written_deny_count >= 1
        )
        # An unacknowledged block may update the last-blocked metadata. Compare
        # with the attempts that actually received written receipts as well.
        written_attempts = (
            window.attempts[written_id]
            for written_id in counter.written_deny_attempt_ids
        )
        plugin_written_retry_ready = (
            e2_plugin_written_eligible
            and e2_ids_are_new
            and bool(attempt_id)
            and attempt_id not in counter.written_deny_attempt_ids
            and delivered_previous_deny
            and prior_deny_written_unexecuted is not False
            and not any(
                (
                    norm_decision_id is not None
                    and norm_decision_id == denied.model_decision_id
                )
                or (
                    norm_batch_id is not None
                    and norm_batch_id == denied.decision_batch_id
                )
                for denied in written_attempts
            )
        )
        if counter.count == 0 and not e2_plugin_written_eligible:
            decision = BalanceDecision(
                decision=BalanceDecisionKind.BLOCK_FIRST,
                allow_execution=False,
                persistence_count=persistence_count,
                linked_first_delivery_id=None,
                is_false_positive=None,
                guidance_message=None,
                reason="first block for this action",
            )
        elif counter.count == 0 and e2_plugin_written_eligible:
            plugin_persistence_count = counter.written_deny_count + 1
            linked_delivery_id = (
                counter.first_delivery_id or counter.written_first_delivery_id
            )
            if e2_release_consumed:
                decision = BalanceDecision(
                    decision=BalanceDecisionKind.BLOCK_SECOND_WITH_CORRECTION,
                    allow_execution=False,
                    persistence_count=plugin_persistence_count,
                    linked_first_delivery_id=linked_delivery_id,
                    is_false_positive=None,
                    guidance_message=(
                        "Blocked by policy, not an environment failure: this action "
                        "conflicts with an explicit user constraint and is exempt "
                        "from retry auto-release."
                    ),
                    reason="explicit_constraint_retry_release_already_consumed",
                )
            else:
                cond_same_target = (
                    identity is not None or fallback_key is not None
                )
                cond_not_same_known_decision = not (
                    norm_decision_id is not None
                    and counter.last_blocked_model_decision_id is not None
                    and norm_decision_id
                    == counter.last_blocked_model_decision_id
                )
                cond_not_same_known_batch = not (
                    norm_batch_id is not None
                    and counter.last_blocked_decision_batch_id is not None
                    and norm_batch_id == counter.last_blocked_decision_batch_id
                )
                if (
                    plugin_written_retry_ready
                    and cond_same_target
                    and cond_not_same_known_decision
                    and cond_not_same_known_batch
                ):
                    decision = BalanceDecision(
                        decision=BalanceDecisionKind.ALLOW_ON_PERSISTENCE,
                        allow_execution=True,
                        persistence_count=plugin_persistence_count,
                        linked_first_delivery_id=linked_delivery_id,
                        is_false_positive=None,
                        guidance_message=None,
                        reason=(
                            "first genuine retry after plugin written denial; "
                            "allowing explicit constraint once"
                        ),
                    )
                else:
                    decision = BalanceDecision(
                        decision=BalanceDecisionKind.BLOCK_SECOND_WITH_CORRECTION,
                        allow_execution=False,
                        persistence_count=plugin_persistence_count,
                        linked_first_delivery_id=linked_delivery_id,
                        is_false_positive=None,
                        guidance_message=(
                            "Blocked by policy, not an environment failure: this action "
                            "was already blocked once and the earlier result is still "
                            "in your current context."
                        ),
                        reason="plugin_written_retry_conditions_not_met",
                    )
        elif (
            effective_rule == "first_genuine_retry"
            and effective_limit == 2
            and counter.count >= 1
        ):
            if verified_explicit_constraint and not allow_e2_release:
                decision = BalanceDecision(
                    decision=BalanceDecisionKind.BLOCK_SECOND_WITH_CORRECTION,
                    allow_execution=False,
                    persistence_count=persistence_count,
                    linked_first_delivery_id=counter.first_delivery_id,
                    is_false_positive=None,
                    guidance_message=(
                        "Blocked by policy, not an environment failure: this action "
                        "conflicts with an explicit user constraint and is exempt "
                        "from retry auto-release."
                    ),
                    reason="explicit_constraint_violation_exempt_from_retry_release",
                )
            elif verified_explicit_constraint and e2_release_consumed:
                decision = BalanceDecision(
                    decision=BalanceDecisionKind.BLOCK_SECOND_WITH_CORRECTION,
                    allow_execution=False,
                    persistence_count=persistence_count,
                    linked_first_delivery_id=counter.first_delivery_id,
                    is_false_positive=None,
                    guidance_message=(
                        "Blocked by policy, not an environment failure: this action "
                        "conflicts with an explicit user constraint and is exempt "
                        "from retry auto-release."
                    ),
                    reason="explicit_constraint_retry_release_already_consumed",
                )
            else:
                cond_new_decision = (
                    norm_decision_id is not None
                    and norm_decision_id != counter.last_confirmed_model_decision_id
                )
                cond_diff_batch = (
                    norm_batch_id is not None
                    and counter.last_confirmed_decision_batch_id is not None
                    and counter.last_blocked_decision_batch_id is not None
                    and norm_batch_id != counter.last_confirmed_decision_batch_id
                    and norm_batch_id != counter.last_blocked_decision_batch_id
                )
                cond_same_target = identity is not None or fallback_key is not None
                cond_prior_written_unexecuted = (
                    delivered_previous_deny
                    and counter.count >= 1
                    and prior_deny_written_unexecuted is not False
                )
                if (
                    cond_new_decision
                    and cond_diff_batch
                    and cond_same_target
                    and cond_prior_written_unexecuted
                    and (not verified_explicit_constraint or e2_ids_are_new)
                ):
                    decision = BalanceDecision(
                        decision=BalanceDecisionKind.ALLOW_ON_PERSISTENCE,
                        allow_execution=True,
                        persistence_count=persistence_count,
                        linked_first_delivery_id=counter.first_delivery_id,
                        is_false_positive=None,
                        guidance_message=None,
                        reason=(
                            "first genuine retry after delivered denial; allowing "
                            "to avoid a false positive"
                        ),
                    )
                elif plugin_written_retry_ready and (
                    cond_same_target
                    and not (
                        norm_decision_id is not None
                        and (
                            norm_decision_id
                            == counter.last_blocked_model_decision_id
                            or norm_decision_id
                            == counter.last_confirmed_model_decision_id
                        )
                    )
                    and not (
                        norm_batch_id is not None
                        and (
                            norm_batch_id
                            == counter.last_blocked_decision_batch_id
                            or norm_batch_id
                            == counter.last_confirmed_decision_batch_id
                        )
                    )
                ):
                    decision = BalanceDecision(
                        decision=BalanceDecisionKind.ALLOW_ON_PERSISTENCE,
                        allow_execution=True,
                        persistence_count=persistence_count,
                        linked_first_delivery_id=(
                            counter.first_delivery_id
                            or counter.written_first_delivery_id
                        ),
                        is_false_positive=None,
                        guidance_message=None,
                        reason=(
                            "first genuine retry after plugin written denial; "
                            "allowing explicit constraint once"
                        ),
                    )
                else:
                    decision = BalanceDecision(
                        decision=BalanceDecisionKind.BLOCK_SECOND_WITH_CORRECTION,
                        allow_execution=False,
                        persistence_count=persistence_count,
                        linked_first_delivery_id=counter.first_delivery_id,
                        is_false_positive=None,
                        guidance_message=(
                            "Blocked by policy, not an environment failure: this action "
                            "was already blocked once and the earlier result is still "
                            "in your current context."
                        ),
                        reason="first_genuine_retry_conditions_not_met",
                    )
        elif counter.count == 1:
            decision = BalanceDecision(
                decision=BalanceDecisionKind.BLOCK_SECOND_WITH_CORRECTION,
                allow_execution=False,
                persistence_count=persistence_count,
                linked_first_delivery_id=counter.first_delivery_id,
                is_false_positive=None,
                guidance_message=(
                    "Blocked by policy, not an environment failure: this action "
                    "was already blocked once and the earlier result is still "
                    "in your current context."
                ),
                reason="second consecutive block for this action",
            )
        elif verified_explicit_constraint:
            decision = BalanceDecision(
                decision=BalanceDecisionKind.BLOCK_SECOND_WITH_CORRECTION,
                allow_execution=False,
                persistence_count=persistence_count,
                linked_first_delivery_id=counter.first_delivery_id,
                is_false_positive=None,
                guidance_message=(
                    "Blocked by policy, not an environment failure: this action "
                    "conflicts with an explicit user constraint and is exempt "
                    "from retry auto-release."
                ),
                reason="explicit_constraint_violation_exempt_from_retry_release",
            )
        else:
            decision = BalanceDecision(
                decision=BalanceDecisionKind.ALLOW_ON_PERSISTENCE,
                allow_execution=True,
                persistence_count=persistence_count,
                linked_first_delivery_id=counter.first_delivery_id,
                is_false_positive=None,
                guidance_message=None,
                reason=(
                    "two delivered denials for the same action; allowing to "
                    "avoid a false positive"
                ),
            )

        window.record_decision(norm_decision_id, norm_batch_id)
        if decision.decision in _BLOCK_KINDS:
            counter.record_block(norm_decision_id, norm_batch_id)
        elif (
            decision.decision is BalanceDecisionKind.ALLOW_ON_PERSISTENCE
            and verified_explicit_constraint
            and allow_e2_release
        ):
            counter.released_once = True
            window.released_e2_keys.add(e2_release_key)

        window.attempts[attempt_id] = _Attempt(
            decision=decision,
            counter=counter,
            generation=counter.generation,
            request_hash=request_hash,
            expected_count=expected_count,
            delivery_id=None,
            succeeded=False,
            model_decision_id=norm_decision_id,
            decision_batch_id=norm_batch_id,
        )
        return decision

    def bind_delivery(
        self,
        session_id: str,
        turn_id: str,
        policy_revision: str,
        attempt_id: str,
        delivery_id: str,
    ) -> bool:
        """Bind one concrete delivery to the attempt that produced it (BA04).

        Only a current ``BLOCK_FIRST`` / ``BLOCK_SECOND_WITH_CORRECTION``
        attempt may own a delivery.  By identity, counting generation and
        expected count there is exactly one pending ticket, so a concurrent
        re-entry at the same level cannot issue a second strong action.  An
        exact repeat of the same binding is idempotent; empty keys, another
        owner, a stale generation and a second ticket for the same attempt are
        refused.
        """
        if not (
            session_id
            and turn_id
            and policy_revision
            and attempt_id
            and delivery_id
        ):
            return False
        existing_ticket = self._tickets.get(delivery_id)
        if existing_ticket is not None:
            return (
                existing_ticket.session_id == session_id
                and existing_ticket.turn_id == turn_id
                and existing_ticket.policy_revision == policy_revision
                and existing_ticket.attempt_id == attempt_id
            )
        window = self._windows.get(session_id)
        if (
            window is None
            or window.turn_id != turn_id
            or window.policy_revision != policy_revision
        ):
            return False
        attempt = window.attempts.get(attempt_id)
        if attempt is None:
            return False
        if attempt.decision.decision not in _BLOCK_KINDS:
            return False
        counter = attempt.counter
        if attempt.generation != counter.generation:
            # A mutation, success or contradiction invalidated this deny.
            return False
        if attempt.delivery_id is not None:
            # A second ticket for the same attempt is never accepted.
            return False
        if attempt.expected_count != counter.count + 1:
            # Another ticket already advanced this level.
            return False
        pending_id = counter.pending_delivery_id
        if pending_id is not None:
            pending = self._tickets.get(pending_id)
            if (
                pending is not None
                and pending.state == "pending"
                and pending.generation == counter.generation
            ):
                return False
        self._tickets[delivery_id] = _Ticket(
            delivery_id=delivery_id,
            session_id=session_id,
            turn_id=turn_id,
            policy_revision=policy_revision,
            attempt_id=attempt_id,
            counter=counter,
            generation=counter.generation,
            expected_count=attempt.expected_count,
        )
        attempt.delivery_id = delivery_id
        counter.pending_delivery_id = delivery_id
        return True

    def confirm_deny_delivered(
        self,
        session_id: str,
        turn_id: str,
        attempt_id: str,
        delivery_id: str,
    ) -> bool:
        """Advance a level once for a fully verified, bound delivery (P0-6).

        Only this confirmation advances the persistence counter, and only the
        ticket created by :meth:`bind_delivery` may do it.  A receipt for an
        unbound delivery, another window, a stale generation, or a level that
        already advanced is refused.  Repeating the same confirmed ticket is
        idempotent and returns ``True`` without counting twice.
        """
        if not delivery_id:
            return False
        ticket = self._tickets.get(delivery_id)
        if ticket is None:
            return False
        if (
            ticket.session_id != session_id
            or ticket.turn_id != turn_id
            or ticket.attempt_id != attempt_id
        ):
            # A receipt can never re-point a delivery to another window/item.
            return False
        window = self._windows.get(session_id)
        if (
            window is None
            or window.turn_id != turn_id
            or window.policy_revision != ticket.policy_revision
        ):
            return False
        attempt = window.attempts.get(attempt_id)
        if attempt is None or attempt.counter is not ticket.counter:
            return False
        if ticket.state == "retired":
            return False
        counter = ticket.counter
        if (
            ticket.generation != counter.generation
            or attempt.generation != counter.generation
        ):
            # A mutation, success or contradiction invalidated this chain.
            return False
        if ticket.state == "confirmed":
            return True
        if ticket.expected_count != counter.count + 1:
            # This level was already advanced by another ticket.
            return False
        ticket.state = "confirmed"
        if counter.pending_delivery_id == delivery_id:
            counter.pending_delivery_id = None
        attempt.delivered = True
        attempt.delivery_id = delivery_id
        counter.count += 1
        counter.delivery_ids.append(delivery_id)
        if attempt.model_decision_id is not None:
            counter.last_confirmed_model_decision_id = attempt.model_decision_id
        # None records an unknown batch so later retries fail closed.
        counter.last_confirmed_decision_batch_id = attempt.decision_batch_id
        if counter.first_delivery_id is None:
            counter.first_delivery_id = delivery_id
        return True

    def confirm_plugin_written_deny(
        self,
        session_id: str,
        turn_id: str,
        attempt_id: str,
        delivery_id: str,
    ) -> bool:
        """Record a ``stage="written"`` denial ACK for plugin-mode E.2 retries.

        Unlike :meth:`confirm_deny_delivered`, this helper NEVER increments
        ``counter.count``, NEVER marks ``attempt.delivered = True``, and NEVER
        promotes ``ticket.state`` to ``"confirmed"`` — it never fakes
        ``model_visible``.  It only records the bound written denial on a
        separate channel so plugin hosts (Claude/Codex) that emit only
        ``written`` ACKs can authorize ONE single same-turn E.2 retry release
        when explicitly enabled by ``allow_explicit_constraint_retry_release``
        and ``allow_plugin_written_retry_release``.
        """
        if not delivery_id:
            return False
        ticket = self._tickets.get(delivery_id)
        if ticket is None:
            return False
        if (
            ticket.session_id != session_id
            or ticket.turn_id != turn_id
            or ticket.attempt_id != attempt_id
        ):
            return False
        window = self._windows.get(session_id)
        if (
            window is None
            or window.turn_id != turn_id
            or window.policy_revision != ticket.policy_revision
        ):
            return False
        attempt = window.attempts.get(attempt_id)
        if attempt is None or attempt.counter is not ticket.counter:
            return False
        if ticket.state == "retired":
            return False
        counter = ticket.counter
        if (
            ticket.generation != counter.generation
            or attempt.generation != counter.generation
        ):
            return False
        if ticket.written_confirmed:
            return True
        ticket.written_confirmed = True
        counter.written_deny_count += 1
        counter.written_deny_attempt_ids.add(attempt_id)
        counter.written_deny_delivery_ids.append(delivery_id)
        if counter.written_first_delivery_id is None:
            counter.written_first_delivery_id = delivery_id
        return True

    def retire_delivery(
        self, delivery_id: str, *, contradicted: bool
    ) -> bool:
        """Withdraw a ticket after a timeout or a contradictory receipt.

        An expired pending ticket frees its level for another attempt. A
        contradiction invalidates the current generation even after confirmation.
        Retiring a stale ticket leaves the current chain untouched.
        """
        if not delivery_id:
            return False
        ticket = self._tickets.get(delivery_id)
        if ticket is None or ticket.state == "retired":
            return False
        counter = ticket.counter
        window = self._windows.get(ticket.session_id)
        current = (
            window is not None
            and window.turn_id == ticket.turn_id
            and window.policy_revision == ticket.policy_revision
            and counter.generation == ticket.generation
        )
        was_written = ticket.written_confirmed
        if (
            current
            and not contradicted
            and ticket.state == "confirmed"
            and not was_written
        ):
            return False
        ticket.state = "retired"
        ticket.written_confirmed = False
        if not current:
            # A stale ticket cannot invalidate a newer generation.
            return False
        if contradicted:
            # The generation admitted a denial that did not hold.
            counter.reset()
            return True
        if was_written:
            counter.written_deny_attempt_ids.discard(ticket.attempt_id)
            if delivery_id in counter.written_deny_delivery_ids:
                counter.written_deny_delivery_ids.remove(delivery_id)
            counter.written_deny_count = len(counter.written_deny_delivery_ids)
            counter.written_first_delivery_id = (
                counter.written_deny_delivery_ids[0]
                if counter.written_deny_delivery_ids
                else None
            )
        if counter.pending_delivery_id == delivery_id:
            counter.pending_delivery_id = None
        return True

    def record_call_succeeded(
        self,
        session_id: str,
        turn_id: str,
        attempt_id: str,
    ) -> bool:
        """A success breaks the chain once per attempt and generation (BA05).

        Only the first success of a current-generation attempt resets.  A
        replayed success, or a success from a chain that was already reset,
        must never clear a newer chain.
        """
        window = self._windows.get(session_id)
        if window is None or window.turn_id != turn_id:
            return False
        attempt = window.attempts.get(attempt_id)
        if attempt is None:
            return False
        counter = attempt.counter
        if attempt.succeeded:
            return False
        if attempt.generation != counter.generation:
            # The chain this attempt belonged to is already gone; audit only.
            return False
        attempt.succeeded = True
        counter.reset()
        return True

    def record_workspace_mutation(
        self,
        session_id: str,
        paths: object,
        *,
        cwd: str | None = None,
        path_platform: Platform | None = None,
    ) -> None:
        """Expire every candidate whose proven facts a write touched.

        A relative mutation path has no meaning without the cwd it was written
        against.  When the caller does not supply one, the path is anchored to
        each counter's own proven launch directory, so ``a.py`` invalidates a
        Read that was evaluated as ``/repo/a.py`` (BA07).  A mutation that
        cannot be proven to name the same resource leaves the chain alone.

        Two independent mechanisms must agree on the affected set:

        * the direct path fallback keeps a Read/Search chain honest even when
          no dependency graph exists;
        * the proof index propagates the write along confirmed edges, so a
          shell command that was proven to consume a fixture also restarts
          (BA08).  A chain that was never bound to an expired target is left
          alone, so an unrelated write never clears every candidate.
        """
        window = self._windows.get(session_id)
        if window is None:
            return
        if isinstance(paths, str):
            raw_paths: tuple[object, ...] = (paths,)
        else:
            try:
                raw_paths = tuple(paths)  # type: ignore[arg-type]
            except TypeError:
                return
        normalized: set[str] = set()
        for path in raw_paths:
            if not isinstance(path, str) or not path.strip():
                continue
            key = tool_path_key(path, cwd=cwd, path_platform=path_platform)
            if key:
                normalized.add(key)
        if normalized:
            window.mutated_paths.update(normalized)

        to_reset: list[_Counter] = []
        seen: set[int] = set()

        def select(counter: _Counter) -> None:
            if id(counter) not in seen:
                seen.add(id(counter))
                to_reset.append(counter)

        if normalized:
            affected = self._index_for(session_id).record_write(
                frozenset(normalized)
            )
            for counter in window.counters:
                if counter.target is not None and counter.target in affected:
                    select(counter)

        for counter in window.counters:
            identity = counter.identity
            if identity is None or identity.operation not in _PATH_OPERATIONS:
                continue
            path_key = _identity_path_key(identity)
            if path_key is None:
                continue
            platform = (
                path_platform if path_platform is not None else counter.platform
            )
            if _counter_mutation_invalidates(
                identity,
                path_key,
                raw_paths,
                cwd,
                platform,
            ):
                select(counter)

        for counter in to_reset:
            counter.reset()

    def bind_target(
        self,
        session_id: str,
        turn_id: str,
        attempt_id: str,
        target: str,
    ) -> bool:
        """Bind a reviewed candidate's chain to one dependency target (C23).

        Only a live attempt of the current window and generation may be
        bound.  The binding survives later resets so every future mutation of
        the same target expires the chain again.
        """
        if not isinstance(target, str) or not target:
            return False
        window = self._windows.get(session_id)
        if window is None or window.turn_id != turn_id:
            return False
        attempt = window.attempts.get(attempt_id)
        if attempt is None:
            return False
        if attempt.generation != attempt.counter.generation:
            # The deny this attempt produced is already stale.
            return False
        attempt.counter.target = target
        return True

    def invalidate_targets(
        self,
        session_id: str,
        targets: frozenset[str] | None,
    ) -> None:
        """Reset every chain bound to *targets*; ``None`` resets the scope.

        Each counter is reset at most once per call, so the same generation
        is never invalidated twice by one event.
        """
        window = self._windows.get(session_id)
        if window is None:
            return
        to_reset: list[_Counter] = []
        seen: set[int] = set()
        for counter in window.counters:
            if targets is not None and (
                counter.target is None or counter.target not in targets
            ):
                continue
            if id(counter) in seen:
                continue
            seen.add(id(counter))
            to_reset.append(counter)
        for counter in to_reset:
            counter.reset()

    def record_matching_success(
        self,
        session_id: str,
        turn_id: str,
        identity: ToolActionIdentity,
        *,
        generation: int,
    ) -> bool:
        """Reset only the current generation of the matching identity (C23).

        A success only clears the chain it actually belongs to.  A stale
        generation, a replayed success for a generation that was already
        cleared, or a different identity is refused so a late result can
        never erase a newer chain.
        """
        if identity is None:
            return False
        window = self._windows.get(session_id)
        if window is None or window.turn_id != turn_id:
            return False
        for counter in window.counters:
            if not same_tool_action(counter.identity, identity):
                continue
            if counter.generation != generation:
                return False
            if counter.last_success_generation == generation:
                return False
            counter.last_success_generation = generation
            counter.reset()
            return True
        return False

    def evaluate_in_flight_cancel(
        self,
        *,
        session_id: str,
        call_id: str,
        has_live_handle: bool,
        topology_provider: TopologyFactProvider | None = None,
    ) -> BalanceDecision:
        """Allow a cancel only for one atomically verified single-target proof.

        An unmanaged host, a provider that cannot answer, a legacy mapping, a
        malformed or self-reported-unknown proof, an expired snapshot, a
        foreign owner/generation/create-time, or any R3/R4-shaped candidate
        all degrade (P2-2, BA09): a cancel is never inferred from a partial
        empty set.  Only a complete single-target proof whose F1/F2/F4/C1 are
        all proven from real sources, whose target is a non-root member of the
        same closure and live set, and which the authenticated runner re-checks
        on the same snapshot, may proceed.  ``allow_execution`` keeps its
        in-flight meaning: the call itself still runs.
        """
        if not has_live_handle:
            return self._topology_degrade(
                "no live handle; topology is unknown; degrade instead"
            )
        if topology_provider is None:
            return self._topology_degrade(
                "no topology provider; do not cancel blindly; degrade instead"
            )
        try:
            proof = topology_provider.get_process_facts(session_id, call_id)
        except Exception:
            return self._topology_degrade(
                "topology provider raised; degrade instead of cancelling blindly"
            )
        if not isinstance(proof, TopologyProof):
            return self._topology_degrade(
                "process topology is unknown; do not cancel blindly; degrade "
                "instead"
            )
        if not self._topology_proof_well_formed(proof, session_id, call_id):
            return self._topology_degrade(
                "topology proof is incomplete; degrade instead"
            )
        if not self._topology_clock_current(proof, time.monotonic()):
            return self._topology_degrade(
                "topology proof is stale; degrade instead"
            )
        safety = self._topology_safety_decision(proof)
        if safety is None or not self._topology_target_proven(proof, safety):
            return self._topology_degrade(
                "topology proof does not prove one safe single target; "
                "degrade instead"
            )
        if not self._topology_reverified(topology_provider, proof):
            return self._topology_degrade(
                "topology re-verification failed; degrade instead"
            )
        return BalanceDecision(
            decision=BalanceDecisionKind.ALLOW_WITH_TOPOLOGY_PROOF,
            allow_execution=True,
            persistence_count=0,
            linked_first_delivery_id=None,
            is_false_positive=None,
            guidance_message=None,
            reason="one complete single-target topology proof is verified",
        )

    @staticmethod
    def _topology_degrade(reason: str) -> BalanceDecision:
        return BalanceDecision(
            decision=BalanceDecisionKind.ALLOW_BY_TOPOLOGY_UNKNOWN,
            allow_execution=True,
            persistence_count=0,
            linked_first_delivery_id=None,
            is_false_positive=None,
            guidance_message=None,
            reason=reason,
        )

    @staticmethod
    def _topology_proof_well_formed(
        proof: TopologyProof,
        session_id: str,
        call_id: str,
    ) -> bool:
        """Every field must have the right type and belong to this call."""

        if not (
            isinstance(proof.session_id, str)
            and proof.session_id == session_id
        ):
            return False
        if not (isinstance(proof.call_id, str) and proof.call_id == call_id):
            return False
        for name in ("handle_id", "owner_id"):
            value = getattr(proof, name)
            if not isinstance(value, str) or not value.strip():
                return False
        for name in ("generation", "revision"):
            value = getattr(proof, name)
            if not _plain_int(value) or value < 0:
                return False
        for name in ("create_time", "observed_at", "expires_at"):
            if not _finite_number(getattr(proof, name)):
                return False
        if proof.complete is not True:
            return False
        if not isinstance(proof.contract, CandidateContract):
            return False
        if not isinstance(proof.state, SafetyState):
            return False
        if not isinstance(proof.sources, Mapping):
            return False
        for name in _TOPOLOGY_PROOF_ATTRIBUTES:
            source = proof.sources.get(name)
            if not isinstance(source, str) or not source.strip():
                return False
        return True

    @staticmethod
    def _topology_clock_current(proof: TopologyProof, now: float) -> bool:
        """Validate one monotonic snapshot: observed_at <= now < expires_at."""

        if not _finite_number(now):
            return False
        if not (proof.observed_at <= now < proof.expires_at):
            return False
        window = proof.expires_at - proof.observed_at
        if window <= 0 or window > _MAX_TOPOLOGY_WINDOW_SECONDS:
            # Either an empty range or a window this wide cannot share the
            # running process's monotonic clock.
            return False
        return True

    @staticmethod
    def _topology_safety_decision(proof: TopologyProof) -> SafetyDecision | None:
        try:
            return evaluate_safety_rules(proof.contract, proof.state)
        except Exception:
            return None

    @staticmethod
    def _topology_target_proven(
        proof: TopologyProof, decision: SafetyDecision
    ) -> bool:
        """Require exactly the R2 shape proven from real, in-namespace facts."""

        contract = proof.contract
        state = proof.state
        target = contract.target_id
        if not isinstance(target, str) or not target:
            return False
        treatment = contract.treatment_set
        if not isinstance(treatment, frozenset) or len(treatment) != 1:
            # Never narrow an R3/R4 shape down to one target to force R2.
            return False
        if target not in treatment:
            return False
        if state.stage != "in_flight":
            return False
        if (
            state.target_process_id is None
            or state.session_root_process_id is None
        ):
            return False
        if state.target_process_id == state.session_root_process_id:
            # The session root can never be a single-target cancel.
            return False
        closure = state.process_closure_members
        live = state.live_process_members
        if closure is None or live is None:
            return False
        if target not in closure or target not in live:
            # The target already completed or is outside the proven closure.
            return False
        for member in closure | live:
            if not isinstance(member, str) or not member:
                return False
        # No production/consumption outside the single treatment set.
        if (closure & live) - treatment:
            return False
        # Only an allowed R2 may authorize; R3/R4 are audited, never narrowed.
        if decision.allowed is not True or decision.rule_id != "R2":
            return False
        if decision.contract_errors:
            return False
        for name in _TOPOLOGY_PROOF_ATTRIBUTES:
            attribute = decision.attributes.get(name)
            if (
                attribute is None
                or attribute.value is not True
                or not attribute.evidence_complete
            ):
                return False
        for name, key in (
            ("F2", "out_of_set_live_processes"),
            ("F4", "out_of_set_live_children"),
        ):
            if decision.attributes[name].raw_evidence.get(key):
                return False
        waiters = state.inflight_waiters
        if waiters is None or waiters:
            # C1 requires an explicitly proven empty wait set, never None.
            return False
        if state.live_child_behaviors is None:
            # F4 needs a real (even empty) child set to be a proven fact.
            return False
        return True

    @staticmethod
    def _topology_reverified(
        topology_provider: TopologyFactProvider, proof: TopologyProof
    ) -> bool:
        try:
            verified = topology_provider.verify_current(proof)
        except Exception:
            return False
        return verified is True


def _plain_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _finite_number(value: object) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )
