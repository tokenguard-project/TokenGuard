"""Per-arm runtime assembly for the online governance coordinator.

This module is the only place that turns an ablation arm plus an explicitly
supplied semantic bundle into a live :class:`OnlineGovernor`.  It never reads
the environment, never constructs a model client, and never imports a host
harness: a missing capability is reported as ``capability_unavailable`` rather
than silently substituting a structure-only stand-in.

The semantic bundle is injected so the same runtime can be produced for every
arm.  A provider or client is bound to the C9 attempt sink only when its arm
actually enables that tier; nested transport retries therefore share the
caller-provided ``next_id`` and stay individually accountable.
"""

from __future__ import annotations

import contextlib
import contextvars
import hashlib
import json
import threading
import weakref
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType, SimpleNamespace
from typing import Any, Final

from src.engine.balance.lightweight_loop import LightweightBalanceLoop
from src.engine.detection.redundancy.ineff_semantic_verifier import (
    DEEPSEEK_CHAT_USAGE_PROTOCOL,
    PROMPT_VERSION_F6,
)
from src.engine.detection.redundancy.online_engine import OnlineDetectionSession
from src.engine.detection.redundancy.online_governor import OnlineGovernor
from src.engine.detection.redundancy.online_policy import (
    AblationArm,
    GOVERNANCE_TEMPLATE_VERSION_V26,
    GOVERNANCE_TEMPLATE_VERSION_V27,
    GOVERNANCE_TEMPLATE_VERSION_V28,
    GOVERNANCE_TEMPLATE_VERSION_V29,
    GOVERNANCE_TEMPLATE_VERSION_V3,
    GOVERNANCE_TEMPLATE_VERSION_V30,
    InterventionAction,
    OnlinePolicyConfig,
    PreIntentGateMode,
    PromptStyle,
    RetryReleaseRule,
    STAGE2_DEFAULT_ACTIONS,
    parse_arm,
    v30_block_wording_texts,
    verified_template_set_digest,
)
from src.engine.detection.redundancy.reminder_balance import (
    quality_gate_texts,
    v29_quality_gate_texts,
)
from src.engine.detection.redundancy.request_detection import RQ1Detector
from src.engine.detection.redundancy.staged_levers import (
    StagedLeverEngine,
    checklist_guided_texts,
    focused_texts,
    v30_concise_texts,
    v30_prompt_texts,
)
from src.engine.modeling.graph.direct_agent import DirectGraphContext
from src.engine.modeling.metrics.rq4_accounting import TrajectoryLedger

Scope = tuple[str, str, str, str, int]

#: The pre-registered policy constant both the policy and the runtime must use.
POLICY_REVISION = "rq4-v1.1-provisional"
#: Governance prompt template version, independent of the F.6 verifier prompt.
GOVERNANCE_PROMPT_VERSION: Final[str] = "governance_prompt_v1"
#: Real fixed model identities; a placeholder never counts as configured.
INTENT_MODEL_ID = "deepseek-chat"
F6_MODEL_ID = "deepseek-flash"
PROVISIONAL_DEFAULT = "PROVISIONAL_DEFAULT"
#: Slots held back from ordinary pre-intent calls for high-risk gates.
DEFAULT_HIGH_RISK_BUDGET_RESERVE: Final[int] = 3
#: Phase C W1 defaults: tight semantic budget and the winning prompt style.
W1_DEFAULT_MAX_INTENT_LLM_CALLS_PER_RUN: Final[int] = 3
W1_DEFAULT_PROMPT_STYLE: Final[PromptStyle] = "explicit_no_recheck"

W1_V30_EXPLORE_STEP_FLOOR: Final[int] = 8
W1_V30_EXPLORE_CALL_FLOOR: Final[int] = 10
W1_V30_EDIT_STALL_MIN_STEPS: Final[int] = 7
W1_V30_FOLD_THRESHOLD_CHARS: Final[int] = 12000
W1_V30_SUBAGENT_F3_MAX_CHARS: Final[int] = 400
W1_V30_SUBAGENT_F3_MAX_PATHS: Final[int] = 1

#: Action table for ``W1-MATURE-V30``: A.1 strictly OBSERVE_ONLY;
#: deterministic redundancy and verified user constraints (B.1/C.1/C.2/E.2)
#: use BLOCK_PRE; D.1/E.1/E.3 use REMIND_POST; F.3/F.6 use GUIDE_POST;
#: F.1/F.2/F.4 stay OBSERVE_ONLY; zero CANCEL_IN_FLIGHT.
W1_MATURE_V30_ACTIONS: Mapping[str, InterventionAction] = MappingProxyType({
    "A.1": InterventionAction.OBSERVE_ONLY,
    "B.1": InterventionAction.BLOCK_PRE,
    "C.1": InterventionAction.BLOCK_PRE,
    "C.2": InterventionAction.BLOCK_PRE,
    "D.1": InterventionAction.REMIND_POST,
    "E.1": InterventionAction.REMIND_POST,
    "E.2": InterventionAction.BLOCK_PRE,
    "E.3": InterventionAction.REMIND_POST,
    "F.1": InterventionAction.OBSERVE_ONLY,
    "F.2": InterventionAction.OBSERVE_ONLY,
    "F.3": InterventionAction.GUIDE_POST,
    "F.4": InterventionAction.OBSERVE_ONLY,
    "F.6": InterventionAction.GUIDE_POST,
})


@dataclass(frozen=True)
class V30SavingsTuning:
    """Parameterized V30 thresholds for clean A/B iteration (e.g. 8/10 -> 6/8)."""

    explore_step_floor: int = W1_V30_EXPLORE_STEP_FLOOR
    explore_call_floor: int = W1_V30_EXPLORE_CALL_FLOOR
    edit_stall_min_steps: int = W1_V30_EDIT_STALL_MIN_STEPS
    post_execute_fold_threshold_chars: int = W1_V30_FOLD_THRESHOLD_CHARS
    # Kept False by default because online_governor.py applies B2-2 exact-repeat
    # pointer replacement to A.1 Read tools too. Phase-2 opt-in only once Read
    # tools are excluded.
    enable_exact_repeat_pointer_replacement: bool = False
    f3_max_chars: int = W1_V30_SUBAGENT_F3_MAX_CHARS
    f3_max_paths: int = W1_V30_SUBAGENT_F3_MAX_PATHS


DEFAULT_V30_TUNING: Final[V30SavingsTuning] = V30SavingsTuning()

ROLE_INTENT = "tool_intent"
ROLE_F6 = "tool_f6"

_CAPABILITY_UNAVAILABLE = "capability_unavailable"
_PASSIVE_ARMS: frozenset[AblationArm] = frozenset(
    {AblationArm.VANILLA, AblationArm.EMPTY_PLUGIN}
)

STAGE2_ARM_PRESETS: Mapping[str, AblationArm] = MappingProxyType({
    "FULL_METHOD": AblationArm.FULL,
    "ABORT_ONLY": AblationArm.NO_REMIND,
    "REMIND_ONLY": AblationArm.NO_BLOCK,
    "NO_BALANCE": AblationArm.NO_BALANCE,
    "VANILLA": AblationArm.VANILLA,
    "EMPTY_PLUGIN": AblationArm.EMPTY_PLUGIN,
    "NO_INTENT": AblationArm.NO_INTENT,
    "NO_INEFF": AblationArm.NO_INEFF,
})


class IntentBudgetExhaustedError(RuntimeError):
    """Raised before a physical intent LLM dispatch when run budget is 0."""

    code = "semantic_budget_exhausted"


_BUDGET_ID_LOCK = threading.Lock()
_NEXT_BUDGET_ID = 0


@dataclass(frozen=True)
class BudgetReservation:
    """One active atomic reservation against a :class:`RunIntentBudget`."""

    token_id: str
    count: int
    owner_thread_id: int
    budget_id: str = ""


class RunIntentBudget:
    """Thread-safe run-level atomic counter shared across main & subagents."""

    def __init__(self, limit: int) -> None:
        global _NEXT_BUDGET_ID
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 0:
            raise ValueError(f"invalid_intent_budget_limit: {limit!r}")
        with _BUDGET_ID_LOCK:
            _NEXT_BUDGET_ID += 1
            self._budget_id = f"budget-{_NEXT_BUDGET_ID}"
        self._lock = threading.Lock()
        self._limit = int(limit)
        self._used = 0
        self._reserved = 0
        self._exhausted_events = 0
        self._active_reservations: dict[str, BudgetReservation] = {}
        self._reservation_remaining: dict[str, int] = {}
        self._next_token = 0
        self._thread_activity = threading.local()

    @property
    def budget_id(self) -> str:
        return self._budget_id

    @property
    def limit(self) -> int:
        return self._limit

    @property
    def used(self) -> int:
        with self._lock:
            return self._used

    @property
    def reserved(self) -> int:
        with self._lock:
            return self._reserved

    @property
    def remaining(self) -> int:
        with self._lock:
            return max(0, self._limit - self._used - self._reserved)

    @property
    def exhausted_events(self) -> int:
        with self._lock:
            return self._exhausted_events

    def has_remaining(self, count: int = 1) -> bool:
        with self._lock:
            return (self._used + self._reserved + count) <= self._limit

    @property
    def used_by_current_thread(self) -> int:
        return getattr(self._thread_activity, "used", 0)

    def record_stage_attempt(self, stage: str) -> None:
        """Record a provider attempt in the calling thread's semantic step."""
        counts = getattr(self._thread_activity, "stage_attempts", None)
        if counts is None:
            counts = self._thread_activity.stage_attempts = {}
        counts[stage] = counts.get(stage, 0) + 1

    def drain_stage_attempts(self) -> dict[str, int]:
        counts = getattr(self._thread_activity, "stage_attempts", {})
        self._thread_activity.stage_attempts = {}
        return counts

    def _bind_thread_reservation(
        self, reservation: BudgetReservation | None
    ) -> BudgetReservation | None:
        """Set the calling thread's active reservation, returning the previous one."""

        previous = getattr(self._thread_activity, "active_reservation", None)
        self._thread_activity.active_reservation = reservation
        return previous

    def bind_step_reservation(
        self, reservation: BudgetReservation | None
    ) -> BudgetReservation | None:
        """Set the calling thread's step reservation, returning the previous one."""

        previous = getattr(self._thread_activity, "step_reservation", None)
        self._thread_activity.step_reservation = reservation
        return previous

    @contextlib.contextmanager
    def use_step_reservation(self, reservation: BudgetReservation | None):
        previous = self.bind_step_reservation(reservation)
        try:
            yield reservation
        finally:
            self.bind_step_reservation(previous)

    def reservation_remaining(self, reservation: BudgetReservation | None) -> int:
        if not isinstance(reservation, BudgetReservation):
            return 0
        if reservation.budget_id != self._budget_id:
            return 0
        with self._lock:
            active = self._active_reservations.get(reservation.token_id)
            if active is not reservation:
                return 0
            return int(self._reservation_remaining.get(reservation.token_id, 0))

    def consume_from_reservation(
        self, reservation: BudgetReservation, count: int = 1
    ) -> bool:
        if isinstance(count, bool) or not isinstance(count, int) or count < 1:
            raise ValueError(f"invalid_budget_consume_count: {count!r}")
        with self._lock:
            if not isinstance(reservation, BudgetReservation):
                return False
            if reservation.budget_id != self._budget_id:
                return False
            active = self._active_reservations.get(reservation.token_id)
            if active is not reservation:
                return False
            rem = self._reservation_remaining.get(reservation.token_id, 0)
            if rem < count:
                return False
            rem -= count
            self._reservation_remaining[reservation.token_id] = rem
            self._reserved -= count
            self._used += count
            if rem == 0:
                del self._active_reservations[reservation.token_id]
                del self._reservation_remaining[reservation.token_id]
        self._thread_activity.used = self.used_by_current_thread + count
        return True

    def try_acquire(self) -> bool:
        # A sink callback fired on the thread holding an active reservation
        # consumes that reservation instead of charging a second slot.
        active_reservation = getattr(
            self._thread_activity, "active_reservation", None
        )
        if active_reservation is not None and self.consume_from_reservation(
            active_reservation, 1
        ):
            if self.reservation_remaining(active_reservation) == 0:
                self._thread_activity.active_reservation = None
            return True
        step_reservation = getattr(
            self._thread_activity, "step_reservation", None
        )
        if step_reservation is not None:
            allowance = getattr(
                self._thread_activity, "step_call_allowance", None
            )
            if allowance is None:
                if self.consume_from_reservation(step_reservation, 1):
                    return True
            elif allowance >= 1:
                if self.consume_from_reservation(step_reservation, 1):
                    self._thread_activity.step_call_allowance = allowance - 1
                    return True
        with self._lock:
            if self._used + self._reserved >= self._limit:
                self._exhausted_events += 1
                return False
            self._used += 1
        self._thread_activity.used = self.used_by_current_thread + 1
        return True

    def try_reserve(self, count: int = 1) -> BudgetReservation | None:
        """Atomically reserve ``count`` slots without charging them yet."""

        if isinstance(count, bool) or not isinstance(count, int) or count < 1:
            raise ValueError(f"invalid_budget_reservation_count: {count!r}")
        with self._lock:
            if self._used + self._reserved + count > self._limit:
                self._exhausted_events += 1
                return None
            self._reserved += count
            self._next_token += 1
            reservation = BudgetReservation(
                token_id=f"reservation-{self._next_token}",
                count=count,
                owner_thread_id=threading.get_ident(),
                budget_id=self._budget_id,
            )
            self._active_reservations[reservation.token_id] = reservation
            self._reservation_remaining[reservation.token_id] = count
            return reservation

    def commit(
        self,
        reservation: BudgetReservation,
        *,
        actual_count: int | None = None,
    ) -> bool:
        """Charge an active reservation once; inactive tokens are a no-op."""

        if not isinstance(reservation, BudgetReservation):
            return False
        if reservation.budget_id != self._budget_id:
            return False
        if actual_count is not None and (
            isinstance(actual_count, bool) or not isinstance(actual_count, int)
        ):
            raise ValueError(f"invalid_budget_actual_count: {actual_count!r}")
        with self._lock:
            active = self._active_reservations.get(reservation.token_id)
            if active is not reservation:
                return False
            del self._active_reservations[reservation.token_id]
            rem = self._reservation_remaining.pop(reservation.token_id, 0)
            self._reserved -= rem
            if actual_count is None:
                charge = rem
            else:
                charge = max(0, min(rem, actual_count))
            self._used += charge
        if charge:
            self._thread_activity.used = self.used_by_current_thread + charge
        return True

    def release(self, reservation: BudgetReservation) -> bool:
        """Return an active reservation's unspent slots; inactive is a no-op."""

        if not isinstance(reservation, BudgetReservation):
            return False
        if reservation.budget_id != self._budget_id:
            return False
        with self._lock:
            active = self._active_reservations.get(reservation.token_id)
            if active is not reservation:
                return False
            del self._active_reservations[reservation.token_id]
            rem = self._reservation_remaining.pop(reservation.token_id, 0)
            self._reserved -= rem
            return True


_BUDGET_REGISTRY_LOCK = threading.Lock()
_SHARED_BUDGETS: (
    "weakref.WeakKeyDictionary[Any, dict[tuple[object, int], RunIntentBudget]]"
) = weakref.WeakKeyDictionary()


def _normalize_run_identity(
    run_identity: tuple[str, str] | str | None,
) -> tuple[object, ...] | None:
    if run_identity is None:
        return None
    if isinstance(run_identity, str):
        return ("run", run_identity)
    if (
        isinstance(run_identity, tuple)
        and len(run_identity) == 2
        and all(isinstance(part, str) for part in run_identity)
    ):
        return ("scope", run_identity[0], run_identity[1])
    raise ValueError("invalid_run_identity")


def _budget_for_runtime(
    semantic: "SemanticRuntime | None",
    *,
    limit: int,
    explicit: RunIntentBudget | None,
    run_identity: tuple[str, str] | str | None = None,
) -> RunIntentBudget:
    if explicit is not None:
        return explicit
    if semantic is None:
        return RunIntentBudget(limit)
    normalized_identity = _normalize_run_identity(run_identity)
    identity_key = ("legacy",) if normalized_identity is None else normalized_identity
    key = (identity_key, limit)
    key_obj = semantic.intent_provider if semantic.intent_provider is not None else semantic
    with _BUDGET_REGISTRY_LOCK:
        try:
            per_key = _SHARED_BUDGETS.get(key_obj)
            if per_key is None:
                per_key = {}
                _SHARED_BUDGETS[key_obj] = per_key
            existing = per_key.get(key)
            if existing is None:
                existing = RunIntentBudget(limit)
                per_key[key] = existing
            return existing
        except TypeError:
            return RunIntentBudget(limit)


def _budget_exhausted_response() -> SimpleNamespace:
    return SimpleNamespace(
        content=None,
        error_kind="budget_exhausted",
        http_status=None,
        initial_request_count=0,
        format_retry_count=0,
        format_retry_recovered=0,
    )


def _is_unissued_budget_response(response: object) -> bool:
    if response is None:
        return False
    if isinstance(response, Mapping):
        return (
            response.get("initial_request_count") == 0
            and response.get("error_kind") == "budget_exhausted"
        )
    return (
        getattr(response, "initial_request_count", None) == 0
        and getattr(response, "error_kind", None) == "budget_exhausted"
    )


class _BudgetedIntentProvider:
    """Thin proxy enforcing run-level atomic budget without touching offline detectors."""

    _GATED_METHODS = frozenset({
        "derive_intent_checklists",
        "derive_intent_records",
        "map_actions_to_checklist",
        "confirm_intent_flag",
        "judge_triggered_action",
        "judge_single_question",
        "judge_premise_rework",
        "judge_repeat_error",
        "judge_low_yield",
        "judge_refusal_lift",
        "analyze_chain",
        "analyze_chain_nodes",
        "match_pattern_semantically",
        "complete_json",
    })

    _UNROUTED_METHODS = frozenset({
        "close",
        "bind_attempt_sink",
        "enable_online_compat",
    })

    def __init__(
        self,
        provider: Any,
        *,
        budget: RunIntentBudget,
        sink_metered: bool,
        attempt_sink: Any | None = None,
        sink_router: Any | None = None,
    ) -> None:
        self._provider = provider
        self._budget = budget
        self._sink_metered = sink_metered
        self._attempt_sink = attempt_sink
        self._sink_router = sink_router

    @property
    def is_available(self) -> bool:
        return bool(getattr(self._provider, "is_available", False))

    def _sink_context(self):
        if self._sink_router is not None and self._attempt_sink is not None:
            return self._sink_router.use_sink(self._attempt_sink)
        return contextlib.nullcontext()

    def __getattr__(self, name: str) -> Any:
        attr = getattr(self._provider, name)
        if not callable(attr):
            return attr
        if name not in self._GATED_METHODS:
            if name.startswith("_") or name in self._UNROUTED_METHODS:
                return attr

            def _routed(*args: Any, **kwargs: Any) -> Any:
                with self._sink_context():
                    return attr(*args, **kwargs)

            return _routed

        def _wrapped(*args: Any, **kwargs: Any) -> Any:
            step_reservation = getattr(
                self._budget._thread_activity, "step_reservation", None
            )
            if (
                step_reservation is not None
                and self._budget.reservation_remaining(step_reservation) >= 1
            ):
                self._budget.record_stage_attempt(name)
                prev_allowance = getattr(
                    self._budget._thread_activity, "step_call_allowance", None
                )
                self._budget._thread_activity.step_call_allowance = 1
                try:
                    if self._sink_metered:
                        try:
                            with self._sink_context():
                                return attr(*args, **kwargs)
                        except IntentBudgetExhaustedError:
                            return _budget_exhausted_response()
                    try:
                        with self._sink_context():
                            response = attr(*args, **kwargs)
                    except IntentBudgetExhaustedError:
                        return _budget_exhausted_response()
                    except BaseException:
                        self._budget.consume_from_reservation(
                            step_reservation, 1
                        )
                        raise
                    if not _is_unissued_budget_response(response):
                        self._budget.consume_from_reservation(
                            step_reservation, 1
                        )
                    return response
                finally:
                    self._budget._thread_activity.step_call_allowance = (
                        prev_allowance
                    )
            reservation = self._budget.try_reserve(1)
            if reservation is None:
                return _budget_exhausted_response()
            self._budget.record_stage_attempt(name)
            if self._sink_metered:
                previous = self._budget._bind_thread_reservation(reservation)
                try:
                    try:
                        with self._sink_context():
                            return attr(*args, **kwargs)
                    except IntentBudgetExhaustedError:
                        return _budget_exhausted_response()
                finally:
                    self._budget._bind_thread_reservation(previous)
                    self._budget.release(reservation)
            try:
                try:
                    with self._sink_context():
                        response = attr(*args, **kwargs)
                except IntentBudgetExhaustedError:
                    return _budget_exhausted_response()
                except BaseException:
                    self._budget.commit(reservation)
                    raise
                if _is_unissued_budget_response(response):
                    self._budget.release(reservation)
                else:
                    self._budget.commit(reservation)
                return response
            finally:
                self._budget.release(reservation)

        return _wrapped


def stage2_policy_for_arm(
    arm: AblationArm | str,
    *,
    policy_revision: str = POLICY_REVISION,
    intent_model: str = INTENT_MODEL_ID,
    f6_semantic_model: str = F6_MODEL_ID,
    enable_f6_online: bool = True,
    enable_f6_online_llm: bool = False,
    subtype_actions: Mapping[str, InterventionAction] | None = None,
    pre_intent_gate_mode: PreIntentGateMode | None = None,
    max_intent_llm_calls_per_run: int = 12,
    post_remind_cooldown_turns: int | None = None,
) -> OnlinePolicyConfig:
    """Build the locked Stage 2 OnlinePolicyConfig preset for an ablation arm.

    * ``FULL_METHOD`` (``full``), ``ABORT_ONLY`` (``no_remind``), and
      ``REMIND_ONLY`` (``no_block``) use ``FIRST_GENUINE_RETRY`` +
      ``balance_persistence_limit=2``, ``pre_intent_gate_mode="first_or_mutating"``,
      and ``post_remind_cooldown_turns=2``.
    * ``NO_BALANCE`` (Method 3) disables ``FIRST_GENUINE_RETRY`` auto-release
      and disables both low-yield overhead gates (``pre_intent_gate_mode="always"``,
      ``post_remind_cooldown_turns=0``), keeping only the R1/E.2 safety floor
      and the shared run-level anomaly safety valve.
    """

    if isinstance(arm, AblationArm):
        resolved_arm = arm
    elif isinstance(arm, str) and arm in STAGE2_ARM_PRESETS:
        resolved_arm = STAGE2_ARM_PRESETS[arm]
    elif isinstance(arm, str) and arm.upper() in STAGE2_ARM_PRESETS:
        resolved_arm = STAGE2_ARM_PRESETS[arm.upper()]
    else:
        resolved_arm = parse_arm(arm, require_explicit=True)

    actions = (
        dict(subtype_actions)
        if subtype_actions is not None
        else dict(STAGE2_DEFAULT_ACTIONS)
    )
    if resolved_arm in _PASSIVE_ARMS:
        return OnlinePolicyConfig(
            policy_revision=policy_revision,
            ablation_arm=resolved_arm,
            subtype_actions=actions,
            intent_model=str(intent_model),
            f6_semantic_model=str(f6_semantic_model),
            enable_f6_online=bool(enable_f6_online),
            enable_f6_online_llm=bool(enable_f6_online_llm),
            retry_release_rule=RetryReleaseRule.LEGACY_THIRD_ATTEMPT,
            balance_persistence_limit=3,
            pre_intent_gate_mode=pre_intent_gate_mode or "first_or_mutating",
            max_intent_llm_calls_per_run=max_intent_llm_calls_per_run,
            post_remind_cooldown_turns=(
                0 if post_remind_cooldown_turns is None else post_remind_cooldown_turns
            ),
        )
    if resolved_arm is AblationArm.NO_BALANCE:
        return OnlinePolicyConfig(
            policy_revision=policy_revision,
            ablation_arm=resolved_arm,
            subtype_actions=actions,
            intent_model=str(intent_model),
            f6_semantic_model=str(f6_semantic_model),
            enable_f6_online=bool(enable_f6_online),
            enable_f6_online_llm=bool(enable_f6_online_llm),
            retry_release_rule=RetryReleaseRule.LEGACY_THIRD_ATTEMPT,
            balance_persistence_limit=3,
            pre_intent_gate_mode=pre_intent_gate_mode or "always",
            max_intent_llm_calls_per_run=max_intent_llm_calls_per_run,
            post_remind_cooldown_turns=(
                0 if post_remind_cooldown_turns is None else post_remind_cooldown_turns
            ),
        )
    return OnlinePolicyConfig(
        policy_revision=policy_revision,
        ablation_arm=resolved_arm,
        subtype_actions=actions,
        intent_model=str(intent_model),
        f6_semantic_model=str(f6_semantic_model),
        enable_f6_online=bool(enable_f6_online),
        enable_f6_online_llm=bool(enable_f6_online_llm),
        retry_release_rule=RetryReleaseRule.FIRST_GENUINE_RETRY,
        balance_persistence_limit=2,
        pre_intent_gate_mode=pre_intent_gate_mode or "first_or_mutating",
        max_intent_llm_calls_per_run=max_intent_llm_calls_per_run,
        post_remind_cooldown_turns=(
            2 if post_remind_cooldown_turns is None else post_remind_cooldown_turns
        ),
    )


_STAGE25_VARIANTS: Mapping[str, str] = MappingProxyType({
    "v0_d": "V0-D",
    "v0d": "V0-D",
    "detect_only": "V0-D",
    "v1": "V1",
    "core_only": "V1",
    "v2a": "V2a",
    "v2b": "V2b",
    "w1_opt": "W1-OPT",
    "w1opt": "W1-OPT",
    "w1_urem": "W1-UREM",
    "uniform_remind": "W1-UREM",
    "w1_uesc": "W1-UESC",
    "uniform_escalate": "W1-UESC",
    "w1_ublk": "W1-UBLK",
    "uniform_block": "W1-UBLK",
    "v0_v3": "V0-V3",
    "v0v3": "V0-V3",
    "v0_d_iso": "V0-V3",
    "w1_v3": "W1-V3",
    "w1v3": "W1-V3",
    "w1_v3_f4silent": "W1-V3-F4SILENT",
    "w1v3_f4silent": "W1-V3-F4SILENT",
    "w1_v3_silent": "W1-V3-F4SILENT",
    "w1_v3_b2": "W1-V3-B2",
    "w1v3_b2": "W1-V3-B2",
    "w1_v3_b2_nofold": "W1-V3-B2-NOFOLD",
    "w1v3_b2_nofold": "W1-V3-B2-NOFOLD",
    "w1_v3_full": "W1-V3-FULL",
    "w1v3_full": "W1-V3-FULL",
    "w1_v3_full_nostag": "W1-V3-FULL-NOSTAG",
    "w1v3_full_nostag": "W1-V3-FULL-NOSTAG",
    "terse_prompt": "TERSE-PROMPT",
    "terseprompt": "TERSE-PROMPT",
    "w1_mature_exp": "W1-MATURE-EXP",
    "w1mature_exp": "W1-MATURE-EXP",
    "w1_mature_v2": "W1-MATURE-V2",
    "w1mature_v2": "W1-MATURE-V2",
    "w1_mature_v2b": "W1-MATURE-V2B",
    "w1mature_v2b": "W1-MATURE-V2B",
    "w1_mature_v22": "W1-MATURE-V22",
    "w1mature_v22": "W1-MATURE-V22",
    "w1_mature_v22_keep": "W1-MATURE-V22-KEEP",
    "w1mature_v22_keep": "W1-MATURE-V22-KEEP",
    "w1_mature_v22_nosem": "W1-MATURE-V22-NOSEM",
    "w1mature_v22_nosem": "W1-MATURE-V22-NOSEM",
    "w1_mature_v22_w1only": "W1-MATURE-V22-W1ONLY",
    "w1mature_v22_w1only": "W1-MATURE-V22-W1ONLY",
    "w1_mature_v22_w12": "W1-MATURE-V22-W12",
    "w1mature_v22_w12": "W1-MATURE-V22-W12",
    "w1_mature_v22_placebo": "W1-MATURE-V22-PLACEBO",
    "w1mature_v22_placebo": "W1-MATURE-V22-PLACEBO",
    "w1_mature_v24": "W1-MATURE-V24",
    "w1_mature_v25": "W1-MATURE-V25",
    "w1_mature_v26": "W1-MATURE-V26",
    "w1_mature_v27": "W1-MATURE-V27",
    "w1_mature_v28": "W1-MATURE-V28",
    "w1_mature_v29": "W1-MATURE-V29",
    "w1_mature_v30": "W1-MATURE-V30",
})

#: Levers switched on by each staged-lever preset.
_V23_LEVERS: Mapping[str, str] = MappingProxyType({
    "W1-MATURE-V24": "explore,page_check,check_streak,finish",
    "W1-MATURE-V25": "explore,page_check,check_streak,finish,request_kind",
    "W1-MATURE-V26": "explore,page_check,check_streak,finish,request_kind",
    "W1-MATURE-V27": (
        "explore,page_check,check_streak,finish,request_kind,write_check,"
        "unasked_edit,edit_stall"
    ),
    "W1-MATURE-V28": (
        "explore,page_check,check_streak,finish,request_kind,write_check,"
        "unasked_edit,edit_stall"
    ),
    "W1-MATURE-V29": (
        "explore,page_check,check_streak,finish,request_kind,write_check,"
        "unasked_edit"
    ),
    "W1-MATURE-V30": (
        "explore,page_check,check_streak,finish,request_kind,write_check,"
        "unasked_edit,edit_stall"
    ),
})

#: Preset B switches ``(B1, B2, B3, detect_only)`` for each Stage 2.5 variant.
_STAGE25_PRESETS: Mapping[str, tuple[bool, bool, bool, bool]] = MappingProxyType({
    "V0-D": (False, False, False, True),
    "V1": (False, False, False, False),
    "V2a": (True, False, False, False),
    "V2b": (True, True, True, False),
})

#: W1 optimized strategy presets share one overhead profile (mutating-only
#: pre-intent gate, reply-intent online disabled, two-turn post-remind
#: cooldown, FIRST_GENUINE_RETRY balance, E.2 BLOCK_PRE) and differ only in
#: the action strategy mode used for the ablation comparison.
_STAGE25_W1_STRATEGY_MODES: Mapping[str, str] = MappingProxyType({
    "W1-OPT": "differentiated",
    "W1-UREM": "uniform_remind",
    "W1-UESC": "uniform_escalate",
    "W1-UBLK": "uniform_block",
})


def build_stage25_policy(
    variant: str,
    *,
    policy_revision: str = POLICY_REVISION,
    intent_model: str = INTENT_MODEL_ID,
    f6_semantic_model: str = F6_MODEL_ID,
    enable_f6_online: bool = True,
    enable_f6_online_llm: bool = False,
    subtype_actions: Mapping[str, InterventionAction] | None = None,
    b1: bool | None = None,
    b2: bool | None = None,
    b3: bool | None = None,
    max_intent_llm_calls_per_run: int | None = None,
    prompt_style: PromptStyle | None = None,
) -> OnlinePolicyConfig:
    """Build one explicit Stage 2.5 development-set governance variant.

    * ``V0-D`` / ``detect_only`` runs the same detectors as ``V1`` but resolves
      every action (and every fallback path) to ``OBSERVE_ONLY`` without using
      a passive ablation arm.
    * ``V1`` / ``core_only`` switches B1, B2 and B3 off.
    * ``V2a`` enables only B1; ``V2b`` enables all three.
    * ``b1``/``b2``/``b3`` independently override the preset B switches for
      diagnostics (B1 = FIRST_GENUINE_RETRY + balance, B2 = pre-intent
      ``first_or_mutating`` gate, B3 = two-turn post-remind cooldown).
    * ``W1-OPT`` / ``W1-UREM`` / ``W1-UESC`` / ``W1-UBLK`` are fixed W1
      presets sharing one overhead profile (``mutating_only`` pre-intent gate,
      reply-intent online disabled, two-turn post-remind cooldown,
      FIRST_GENUINE_RETRY + balance limit 2) and differing only in
      ``strategy_mode`` (``differentiated``, ``uniform_remind``,
      ``uniform_escalate``, ``uniform_block``).
    * ``V0-V3`` / ``W1-V3`` / ``W1-V3-F4SILENT`` are TokenGuard-v3 presets
      using the zero-cost ``scoped_zero_cost`` pre-intent gate and the v3
      governance template identity.  All v3 presets default to
      ``max_intent_llm_calls_per_run=0`` unless explicitly overridden.
    * ``W1-V3-B2`` / ``W1-V3-B2-NOFOLD`` extend ``W1-V3`` with post-execute
      folding, exact-repeat pointer replacement and the F.2 chunk-merge guide;
      ``W1-V3-FULL`` / ``W1-V3-FULL-NOSTAG`` add the stagnation breaker and
      the full-write patch guide.  Each ``-NOFOLD`` / ``-NOSTAG`` spelling is
      the matching ablation.
    * ``TERSE-PROMPT`` is the low-cost prompt baseline: the ``V0-V3``
      observe-only isolated floor plus the terse-prompt marker, independent
      of TokenGuard governance.
    * ``W1-MATURE-EXP`` extends the W1-V3 family: it retires F.6 online
      (both structural and LLM verifier disabled), separates authorized and
      evidence scope, and enables the sparse semantic exploration-drift check.
    * ``W1-MATURE-V2`` extends the W1-V3 family: it retires F.6 online (both
      structural and LLM verifier disabled), separates authorized and evidence
      scope, enables staged behavior governance (3 semantic calls / 2 visible
      reminders) and narrows the F.4 stage-2 filter.
      ``W1-MATURE-V2B`` adds exact-repeat pointer replacement, post-execute
      folding (threshold 12000 chars) and selective append-time narrowing.
    * ``W1-MATURE-V22`` is the V2.2 breakthrough preset: it drops low-leverage
      subtypes (F.4, F.2 and pre-exec A.1) to ``OBSERVE_ONLY``, silences F.4
      and enables the V2.2 staged tracker; ``-KEEP`` keeps those actions,
      ``-NOSEM`` disables the semantic check, ``-W1ONLY`` / ``-W12`` isolate
      the enabled windows and ``-PLACEBO`` emits neutral checkpoints.

    The E.2 explicit-prohibition floor is always retained: E.2 stays
    ``BLOCK_PRE`` with structural-match enforcement.
    """

    if not isinstance(variant, str):
        raise ValueError("invalid_stage25_variant")
    normalized = variant.strip().lower().replace("-", "_")
    canonical = _STAGE25_VARIANTS.get(normalized)
    if canonical is None:
        raise ValueError("invalid_stage25_variant")
    for flag in (b1, b2, b3):
        if flag is not None and not isinstance(flag, bool):
            raise ValueError("invalid_stage25_flag")
    w1_strategy_mode = _STAGE25_W1_STRATEGY_MODES.get(canonical)
    is_v0_v3 = canonical == "V0-V3"
    is_terse_prompt = canonical == "TERSE-PROMPT"
    is_w1_v3 = canonical in (
        "W1-V3",
        "W1-V3-F4SILENT",
        "W1-V3-B2",
        "W1-V3-B2-NOFOLD",
        "W1-V3-FULL",
        "W1-V3-FULL-NOSTAG",
        "W1-MATURE-EXP",
        "W1-MATURE-V2",
        "W1-MATURE-V2B",
        "W1-MATURE-V22",
        "W1-MATURE-V22-KEEP",
        "W1-MATURE-V22-NOSEM",
        "W1-MATURE-V22-W1ONLY",
        "W1-MATURE-V22-W12",
        "W1-MATURE-V22-PLACEBO",
        *_V23_LEVERS,
    )
    if (w1_strategy_mode is not None or is_w1_v3) and any(
        flag is not None for flag in (b1, b2, b3)
    ):
        raise ValueError("stage25_w1_fixed_preset")
    if (is_v0_v3 or is_terse_prompt) and any(
        flag is not None for flag in (b1, b2, b3)
    ):
        raise ValueError("stage25_detect_only_fixed_detection")
    detect_only = False
    use_b1 = False
    use_b2 = False
    use_b3 = False
    if w1_strategy_mode is None and not (
        is_v0_v3 or is_terse_prompt or is_w1_v3
    ):
        base_b1, base_b2, base_b3, detect_only = _STAGE25_PRESETS[canonical]
        if detect_only and any(flag is not None for flag in (b1, b2, b3)):
            raise ValueError("stage25_detect_only_fixed_detection")
        use_b1 = base_b1 if b1 is None else b1
        use_b2 = base_b2 if b2 is None else b2
        use_b3 = base_b3 if b3 is None else b3

    if canonical == "W1-MATURE-V30":
        actions = (
            dict(subtype_actions)
            if subtype_actions is not None
            else dict(W1_MATURE_V30_ACTIONS)
        )
        if (
            actions.get("A.1", InterventionAction.OBSERVE_ONLY)
            is not InterventionAction.OBSERVE_ONLY
        ):
            raise ValueError("v30_a1_must_be_observe_only")
        if any(
            value is InterventionAction.CANCEL_IN_FLIGHT
            for value in actions.values()
        ):
            raise ValueError("v30_cancel_in_flight_disallowed")
    else:
        actions = (
            dict(subtype_actions)
            if subtype_actions is not None
            else dict(STAGE2_DEFAULT_ACTIONS)
        )
        if (
            "E.2" in actions
            and actions["E.2"] is not InterventionAction.BLOCK_PRE
        ):
            raise ValueError("invalid_e2_bottom_line")
        actions["E.2"] = InterventionAction.BLOCK_PRE

    if is_v0_v3 or is_terse_prompt or is_w1_v3:
        if max_intent_llm_calls_per_run is not None:
            effective_max_calls = max_intent_llm_calls_per_run
        else:
            effective_max_calls = 0
        effective_prompt_style: PromptStyle = (
            W1_DEFAULT_PROMPT_STYLE if prompt_style is None else prompt_style
        )
        if canonical in _V23_LEVERS and prompt_style is None:
            # No "move on without re-checking" tail, least of all on a failure.
            effective_prompt_style = "direct_action"
        if is_v0_v3 or is_terse_prompt:
            return OnlinePolicyConfig(
                policy_revision=policy_revision,
                ablation_arm=AblationArm.FULL,
                subtype_actions=actions,
                intent_model=str(intent_model),
                f6_semantic_model=str(f6_semantic_model),
                enable_f6_online=bool(enable_f6_online),
                enable_f6_online_llm=bool(enable_f6_online_llm),
                retry_release_rule=RetryReleaseRule.FIRST_GENUINE_RETRY,
                balance_persistence_limit=2,
                semantic_block_requires_structural_match=True,
                pre_intent_gate_mode="scoped_zero_cost",
                max_intent_llm_calls_per_run=effective_max_calls,
                post_remind_cooldown_turns=5,
                enable_reply_intent_online=False,
                stage25_variant=canonical,
                detect_only=True,
                stage25_balance_enabled=True,
                strategy_mode="differentiated",
                prompt_style=effective_prompt_style,
                enforce_workspace_isolation_when_detect_only=True,
                governance_template_version=GOVERNANCE_TEMPLATE_VERSION_V3,
                terse_prompt_baseline=is_terse_prompt,
            )
        effective_enable_f6_online = bool(enable_f6_online)
        effective_enable_f6_online_llm = bool(enable_f6_online_llm)
        if canonical in (
            "W1-MATURE-EXP",
            "W1-MATURE-V2",
            "W1-MATURE-V2B",
            "W1-MATURE-V22",
            "W1-MATURE-V22-KEEP",
            "W1-MATURE-V22-NOSEM",
            "W1-MATURE-V22-W1ONLY",
            "W1-MATURE-V22-W12",
            "W1-MATURE-V22-PLACEBO",
            *_V23_LEVERS,
        ):
            effective_enable_f6_online = False
            effective_enable_f6_online_llm = False
        f4_silent = canonical == "W1-V3-F4SILENT"
        b2_controls: dict[str, Any] = {}
        if canonical in (
            "W1-V3-B2",
            "W1-V3-B2-NOFOLD",
            "W1-V3-FULL",
            "W1-V3-FULL-NOSTAG",
        ):
            b2_controls = {
                "enable_post_execute_folding": canonical in (
                    "W1-V3-B2",
                    "W1-V3-FULL",
                    "W1-V3-FULL-NOSTAG",
                ),
                "post_execute_fold_threshold_chars": 20000,
                "enable_exact_repeat_pointer_replacement": True,
                "enable_f2_chunk_merge_guide": True,
                "f2_chunk_merge_max_remaining_lines": 600,
            }
        if canonical in ("W1-V3-FULL", "W1-V3-FULL-NOSTAG"):
            b2_controls.update({
                "enable_stagnation_breaker": canonical == "W1-V3-FULL",
                "stagnation_repeat_threshold": 3,
                "enable_full_write_patch_guide": True,
            })
        if canonical == "W1-MATURE-EXP":
            b2_controls.update({
                "separate_authorized_and_evidence_scope": True,
                "enable_exploration_drift_semantic": True,
                "exploration_drift_streak_threshold": 8,
                "exploration_drift_turn_threshold": 5,
                "exploration_drift_max_calls": 2,
                "exploration_drift_cooldown_calls": 6,
            })
        if canonical in ("W1-MATURE-V2", "W1-MATURE-V2B"):
            b2_controls.update({
                "separate_authorized_and_evidence_scope": True,
                "enable_staged_behavior_governance": True,
                "staged_max_semantic_calls": 3,
                "staged_max_visible_reminders": 2,
                "f4_narrow_stage2_filter": True,
            })
        if canonical in _V23_LEVERS:
            b2_controls.update({
                "separate_authorized_and_evidence_scope": True,
                "enable_staged_behavior_governance": True,
                "staged_max_semantic_calls": 3,
                "staged_max_visible_reminders": 4,
                "f4_narrow_stage2_filter": True,
                "staged_enable_w1": False,
                "staged_enable_w2": False,
                "staged_enable_w3": False,
                "staged_enable_semantic": True,
                "staged_levers": _V23_LEVERS[canonical],
            })
        template_version = GOVERNANCE_TEMPLATE_VERSION_V3
        if canonical in (
            "W1-MATURE-V26",
            "W1-MATURE-V27",
            "W1-MATURE-V28",
            "W1-MATURE-V29",
        ):
            template_version = GOVERNANCE_TEMPLATE_VERSION_V26
            b2_controls.update({
                "verified_feedback": True,
                "governance_template_digest": verified_template_set_digest(),
            })
        if canonical in ("W1-MATURE-V27", "W1-MATURE-V28", "W1-MATURE-V29"):
            b2_controls.update({
                "focused_feedback": True,
                # Settled in the V22 comparison, and V23 to V26 left it out.
                "staged_drop_low_leverage": True,
            })
        if canonical == "W1-MATURE-V27":
            template_version = GOVERNANCE_TEMPLATE_VERSION_V27
            b2_controls.update({
                "governance_template_digest": hashlib.sha256(
                    json.dumps(
                        [verified_template_set_digest(), focused_texts()], sort_keys=True
                    ).encode("utf-8")
                ).hexdigest(),
            })
        if canonical == "W1-MATURE-V28":
            template_version = GOVERNANCE_TEMPLATE_VERSION_V28
            b2_controls.update({
                "governance_template_digest": hashlib.sha256(
                    json.dumps(
                        [
                            verified_template_set_digest(),
                            focused_texts(),
                            quality_gate_texts(),
                        ],
                        sort_keys=True,
                    ).encode("utf-8")
                ).hexdigest(),
                "balance_quality_gate": True,
            })
        if canonical == "W1-MATURE-V29":
            template_version = GOVERNANCE_TEMPLATE_VERSION_V29
            b2_controls.update({
                "governance_template_digest": hashlib.sha256(
                    json.dumps(
                        [
                            verified_template_set_digest(),
                            focused_texts(),
                            quality_gate_texts(),
                            v29_quality_gate_texts(),
                            checklist_guided_texts(),
                        ],
                        sort_keys=True,
                    ).encode("utf-8")
                ).hexdigest(),
                "balance_quality_gate": True,
                "checklist_guided": True,
            })
        if canonical == "W1-MATURE-V30":
            template_version = GOVERNANCE_TEMPLATE_VERSION_V30
            b2_controls.update({
                "verified_feedback": True,
                "focused_feedback": True,
                "staged_drop_low_leverage": True,
                "balance_quality_gate": True,
                "checklist_guided": True,
                "enable_post_execute_folding": False,
                "post_execute_fold_threshold_chars": (
                    W1_V30_FOLD_THRESHOLD_CHARS
                ),
                "enable_exact_repeat_pointer_replacement": False,
                "enable_selective_append_narrowing": False,
                "enable_f2_chunk_merge_guide": False,
                "f2_chunk_merge_max_remaining_lines": 600,
                "enable_full_write_patch_guide": False,
                "enable_stagnation_breaker": False,
                "stagnation_repeat_threshold": 3,
                "allow_e2_retry_release": True,
                "v30_specific_block_wording": True,
                "governance_template_digest": hashlib.sha256(
                    json.dumps(
                        [
                            verified_template_set_digest(),
                            focused_texts(),
                            quality_gate_texts(),
                            v29_quality_gate_texts(),
                            checklist_guided_texts(),
                            v30_concise_texts(),
                            v30_block_wording_texts(),
                            v30_prompt_texts(),
                        ],
                        sort_keys=True,
                    ).encode("utf-8")
                ).hexdigest(),
            })
        if canonical == "W1-MATURE-V2B":
            b2_controls.update({
                "enable_exact_repeat_pointer_replacement": True,
                "enable_post_execute_folding": True,
                "post_execute_fold_threshold_chars": 12000,
                "enable_selective_append_narrowing": True,
            })
        if canonical in (
            "W1-MATURE-V22",
            "W1-MATURE-V22-KEEP",
            "W1-MATURE-V22-NOSEM",
            "W1-MATURE-V22-W1ONLY",
            "W1-MATURE-V22-W12",
            "W1-MATURE-V22-PLACEBO",
        ):
            b2_controls.update({
                "separate_authorized_and_evidence_scope": True,
                "enable_staged_behavior_governance": True,
                "staged_max_semantic_calls": 3,
                "staged_max_visible_reminders": 2,
                "staged_v22_mode": True,
                "staged_enable_w1": True,
                "staged_enable_w2": True,
                "staged_enable_w3": True,
                "staged_enable_semantic": True,
                "staged_drop_low_leverage": True,
                "f4_narrow_stage2_filter": False,
            })
            if canonical == "W1-MATURE-V22-KEEP":
                b2_controls.update({
                    "staged_drop_low_leverage": False,
                    "f4_narrow_stage2_filter": True,
                })
            elif canonical == "W1-MATURE-V22-NOSEM":
                b2_controls["staged_enable_semantic"] = False
            elif canonical == "W1-MATURE-V22-W1ONLY":
                b2_controls.update({
                    "staged_enable_w2": False,
                    "staged_enable_w3": False,
                })
            elif canonical == "W1-MATURE-V22-W12":
                b2_controls["staged_enable_w3"] = False
            elif canonical == "W1-MATURE-V22-PLACEBO":
                b2_controls.update({
                    "staged_placebo_mode": True,
                    "staged_enable_semantic": False,
                    "enable_f2_chunk_merge_guide": False,
                    "enable_stagnation_breaker": False,
                    "enable_full_write_patch_guide": False,
                    "enable_exploration_drift_semantic": False,
                    "f4_narrow_stage2_filter": False,
                })
                actions = {
                    key: InterventionAction.OBSERVE_ONLY for key in actions
                }
                f4_silent = True
        if b2_controls.get("staged_drop_low_leverage"):
            actions["F.4"] = InterventionAction.OBSERVE_ONLY
            actions["F.2"] = InterventionAction.OBSERVE_ONLY
            actions["A.1"] = InterventionAction.OBSERVE_ONLY
            if canonical in (
                "W1-MATURE-V27",
                "W1-MATURE-V28",
                "W1-MATURE-V29",
                "W1-MATURE-V30",
            ):
                # In the first large batch it changed nothing: no repeat after
                # it in 20 of 27 runs, against 16 of 22 without a note.
                actions["F.1"] = InterventionAction.OBSERVE_ONLY
            f4_silent = True
        return OnlinePolicyConfig(
            policy_revision=policy_revision,
            ablation_arm=AblationArm.FULL,
            subtype_actions=actions,
            intent_model=str(intent_model),
            f6_semantic_model=str(f6_semantic_model),
            enable_f6_online=effective_enable_f6_online,
            enable_f6_online_llm=effective_enable_f6_online_llm,
            retry_release_rule=RetryReleaseRule.FIRST_GENUINE_RETRY,
            balance_persistence_limit=2,
            semantic_block_requires_structural_match=True,
            pre_intent_gate_mode="scoped_zero_cost",
            max_intent_llm_calls_per_run=effective_max_calls,
            post_remind_cooldown_turns=5,
            enable_reply_intent_online=False,
            stage25_variant=canonical,
            detect_only=False,
            stage25_balance_enabled=True,
            strategy_mode="differentiated",
            prompt_style=effective_prompt_style,
            f4_guidance_mode="silent" if f4_silent else "v3_anchored",
            f4_repeat_threshold=3,
            f4_session_cap=0 if f4_silent else 1,
            balance_soft_reminder_session_cap=(
                0
                if canonical in (
                    "W1-MATURE-V28",
                    "W1-MATURE-V29",
                    "W1-MATURE-V30",
                )
                else 4
            ),
            balance_ineffective_pause_threshold=2,
            balance_dedup_per_subtype_op=True,
            balance_receipt_count_mode="host_aware_receipt",
            v3_remove_narrow_reads_wording=True,
            governance_template_version=template_version,
            **b2_controls,
        )

    if w1_strategy_mode is not None:
        effective_max_calls = (
            W1_DEFAULT_MAX_INTENT_LLM_CALLS_PER_RUN
            if max_intent_llm_calls_per_run is None
            else max_intent_llm_calls_per_run
        )
        effective_prompt_style: PromptStyle = (
            W1_DEFAULT_PROMPT_STYLE if prompt_style is None else prompt_style
        )
        return OnlinePolicyConfig(
            policy_revision=policy_revision,
            ablation_arm=AblationArm.FULL,
            subtype_actions=actions,
            intent_model=str(intent_model),
            f6_semantic_model=str(f6_semantic_model),
            enable_f6_online=bool(enable_f6_online),
            enable_f6_online_llm=bool(enable_f6_online_llm),
            retry_release_rule=RetryReleaseRule.FIRST_GENUINE_RETRY,
            balance_persistence_limit=2,
            semantic_block_requires_structural_match=True,
            pre_intent_gate_mode="mutating_only",
            max_intent_llm_calls_per_run=effective_max_calls,
            post_remind_cooldown_turns=2,
            enable_reply_intent_online=False,
            stage25_variant=canonical,
            detect_only=False,
            stage25_balance_enabled=True,
            strategy_mode=w1_strategy_mode,
            prompt_style=effective_prompt_style,
        )

    effective_max_calls = (
        12 if max_intent_llm_calls_per_run is None else max_intent_llm_calls_per_run
    )
    effective_prompt_style = (
        "direct_action" if prompt_style is None else prompt_style
    )
    return OnlinePolicyConfig(
        policy_revision=policy_revision,
        ablation_arm=AblationArm.FULL,
        subtype_actions=actions,
        intent_model=str(intent_model),
        f6_semantic_model=str(f6_semantic_model),
        enable_f6_online=bool(enable_f6_online),
        enable_f6_online_llm=bool(enable_f6_online_llm),
        retry_release_rule=(
            RetryReleaseRule.FIRST_GENUINE_RETRY
            if use_b1
            else RetryReleaseRule.LEGACY_THIRD_ATTEMPT
        ),
        balance_persistence_limit=2 if use_b1 else 3,
        semantic_block_requires_structural_match=True,
        pre_intent_gate_mode="first_or_mutating" if use_b2 else "always",
        max_intent_llm_calls_per_run=effective_max_calls,
        post_remind_cooldown_turns=2 if use_b3 else 0,
        stage25_variant=canonical,
        detect_only=detect_only,
        stage25_balance_enabled=bool(use_b1),
        prompt_style=effective_prompt_style,
    )


def _is_v30_policy(policy: OnlinePolicyConfig) -> bool:
    """True when *policy* represents V30, including local_only V30 runs."""

    return (
        policy.stage25_variant == "W1-MATURE-V30"
        or policy.governance_template_version == GOVERNANCE_TEMPLATE_VERSION_V30
        or bool(policy.v30_specific_block_wording)
    )


def build_v30_staged_lever_engine(
    policy: OnlinePolicyConfig,
    *,
    tuning: V30SavingsTuning | None = None,
    delegated_prompt: str | None = None,
    max_visible: int | None = None,
) -> StagedLeverEngine:
    """Build a ``StagedLeverEngine`` aligned with ``W1-MATURE-V30`` settings."""
    cfg = DEFAULT_V30_TUNING if tuning is None else tuning
    lever_names = [
        item.strip()
        for item in str(
            policy.staged_levers or _V23_LEVERS["W1-MATURE-V30"]
        ).split(",")
        if item.strip()
    ]
    is_v30 = _is_v30_policy(policy)
    return StagedLeverEngine(
        lever_names,
        max_visible=(
            int(policy.staged_max_visible_reminders)
            if max_visible is None
            else int(max_visible)
        ),
        verified=bool(policy.verified_feedback),
        focused=bool(policy.focused_feedback),
        quality_gate=bool(policy.balance_quality_gate),
        checklist_guided=bool(policy.checklist_guided),
        concise_v30=is_v30,
        explore_step_floor=cfg.explore_step_floor if is_v30 else None,
        explore_call_floor=cfg.explore_call_floor if is_v30 else None,
        edit_stall_min_steps=cfg.edit_stall_min_steps,
        delegated_prompt=delegated_prompt,
    )


def _number(value: object) -> int | float | None:
    """Return a usable numeric usage counter, or ``None`` when unknown."""

    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return value
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        try:
            return int(text)
        except ValueError:
            try:
                return float(text)
            except ValueError:
                return None
    return None


def normalize_usage(raw: object) -> dict[str, int | float | None]:
    """Normalize provider usage without inventing a cache column.

    ``prompt_tokens`` and ``completion_tokens`` are copied as reported.  A cache
    hit is only trusted when it is given and, if a miss is also reported, hit
    plus miss equals the total prompt tokens.  Everything else stays unknown
    (``None``) rather than being filled with zero.
    """

    usage = raw if isinstance(raw, Mapping) else {}
    prompt = _number(usage.get("prompt_tokens"))
    completion = _number(usage.get("completion_tokens"))
    hit = _number(usage.get("prompt_cache_hit_tokens"))
    miss = _number(usage.get("prompt_cache_miss_tokens"))
    cache_read = None
    if hit is not None and (
        miss is None or prompt is None or hit + miss == prompt
    ):
        cache_read = hit
    return {
        "input_tokens": prompt,
        "output_tokens": completion,
        "cache_read_tokens": cache_read,
        "cache_write_tokens": None,
        "input_includes_cache": True,
    }


@dataclass
class _AttemptRequestState:
    request_id: str
    attempt: int = 0
    step_deadline: float | None = None
    lock: threading.Lock = field(default_factory=threading.Lock)


class _AttemptSink:
    """Bridge a C9 attempt binding onto the caller's C12-shaped emit.

    The C9 transport binding allocates one attempt id per physical call and
    emits a revision before and after it.  This sink rewrites that row into the
    runtime vocabulary (role, scope-qualified attempt id, normalized usage)
    while keeping the two revisions separate.

    Each logical request has its own state. Copied contexts share the request's
    counter so concurrent transport calls allocate distinct attempt numbers.
    At emit time the immutable identity is recovered from the attempt id that
    :meth:`next_id` already allocated (the
    exact ``run:actor:`` prefix is known, the last colon separates the physical
    attempt number, and the request id may itself contain colons).  Because the
    row is parsed rather than read from the mutable current request, a late
    completion stays bound to the request that opened it.  A missing or
    malformed attempt id fails closed instead of forging a metered attempt.
    """

    def __init__(
        self,
        *,
        run_id: str,
        actor_id: str,
        emit: Callable[[Mapping[str, object]], None],
        intent_budget: RunIntentBudget | None = None,
        deadline: Callable[[], float] | None = None,
    ) -> None:
        self._run_id = run_id
        self._actor_id = actor_id
        self._emit = emit
        self._intent_budget = intent_budget
        self._deadline = deadline
        self._request: contextvars.ContextVar[_AttemptRequestState | None] = (
            contextvars.ContextVar("attempt_request", default=None)
        )

    def begin_request(self, request_id: str) -> None:
        self._request.set(_AttemptRequestState(request_id=str(request_id)))

    def _state(self) -> _AttemptRequestState:
        state = self._request.get()
        if state is None:
            state = _AttemptRequestState(request_id="")
            self._request.set(state)
        return state

    def set_step_deadline(self, deadline: float | None) -> None:
        state = self._state()
        with state.lock:
            state.step_deadline = deadline

    def deadline(self) -> float:
        base = self._deadline() if callable(self._deadline) else float("inf")
        state = self._state()
        with state.lock:
            step = state.step_deadline
        if step is None:
            return float(base)
        return min(float(base), float(step))

    def next_id(self) -> str:
        state = self._state()
        with state.lock:
            state.attempt += 1
            return f"{self._run_id}:{self._actor_id}:{state.request_id}:{state.attempt}"

    def _identity(self, raw: object) -> tuple[str, int] | None:
        """Recover ``(request_id, attempt_no)`` from an allocated attempt id."""

        if not isinstance(raw, str):
            return None
        prefix = f"{self._run_id}:{self._actor_id}:"
        if not raw.startswith(prefix):
            return None
        request_id, separator, suffix = raw[len(prefix):].rpartition(":")
        if not separator or not request_id or not suffix.isdigit():
            return None
        attempt_no = int(suffix)
        if attempt_no < 1:
            return None
        return request_id, attempt_no

    @staticmethod
    def _role(raw: object) -> str:
        if raw == "provider":
            return ROLE_INTENT
        if raw == "verifier":
            return ROLE_F6
        return str(raw or "")

    def __call__(self, row: Mapping[str, object]) -> None:
        identity = self._identity(row.get("attempt_id"))
        if identity is None:
            raise ValueError("attempt_id_invalid")
        request_id, attempt_no = identity
        raw_usage = row.get("usage")
        usage = normalize_usage(raw_usage)
        # A missing write column is only a structural zero when the trusted
        # attempt record explicitly carries the fixed official DeepSeek
        # Chat Completions protocol.  The marker is never inferred from the
        # answer, a missing counter, the public model id or the role, so an
        # arbitrary OpenAI-compatible route keeps an unknown write column.
        if row.get("usage_protocol") == DEEPSEEK_CHAT_USAGE_PROTOCOL:
            usage["write_applicable"] = False
        role = self._role(row.get("role"))
        revision = row.get("revision")
        if (
            self._intent_budget is not None
            and role == ROLE_INTENT
            and revision == 0
        ):
            if not self._intent_budget.try_acquire():
                raise IntentBudgetExhaustedError("semantic_budget_exhausted")
        emitted: dict[str, object] = {
            "attempt_id": [
                self._run_id,
                self._actor_id,
                request_id,
                attempt_no,
            ],
            "role": role,
            "model_id": row.get("model_id"),
            "revision": revision,
            "status": row.get("status"),
            "latency_ms": row.get("latency_ms"),
            "usage": usage,
            "raw_usage": dict(raw_usage)
            if isinstance(raw_usage, Mapping)
            else {},
        }
        for key in (
            "lifecycle",
            "ttl_bucket",
            "prefix_hash",
            "provider_request_id",
            "retry_of",
            "model_revision",
            "route",
            "started_at",
            "ended_at",
        ):
            value = row.get(key)
            if value is not None:
                emitted[key] = value
        self._emit(emitted)


class _ThreadRoutedAttemptSink:
    """Route a shared provider's attempts to the active context's sink."""

    def __init__(self) -> None:
        self._var: contextvars.ContextVar[tuple[_AttemptSink, ...]] = (
            contextvars.ContextVar("attempt_sink_stack", default=())
        )
        self._default_sink: _AttemptSink | None = None

    def set_default_sink(self, sink: _AttemptSink) -> None:
        self._default_sink = sink

    def _current(self) -> _AttemptSink:
        stack = self._var.get()
        if stack:
            return stack[-1]
        if self._default_sink is None:
            raise RuntimeError("attempt_sink_unbound")
        return self._default_sink

    @contextlib.contextmanager
    def use_sink(self, sink: _AttemptSink | None):
        if sink is None:
            yield
            return
        current = self._var.get()
        token = self._var.set(current + (sink,))
        try:
            yield
        finally:
            self._var.reset(token)

    def __call__(self, row: Mapping[str, object]) -> None:
        self._current()(row)

    def next_id(self) -> str:
        return self._current().next_id()

    def deadline(self) -> float:
        return self._current().deadline()


_PROVIDER_SINK_ROUTERS: weakref.WeakKeyDictionary[
    Any, _ThreadRoutedAttemptSink
] = weakref.WeakKeyDictionary()
_UNHASHABLE_PROVIDER_ROUTERS: dict[
    int, tuple[Any, _ThreadRoutedAttemptSink]
] = {}
_PROVIDER_SINK_ROUTERS_LOCK = threading.Lock()


def _bind_routed_attempt_sink(
    provider: Any, sink: _AttemptSink
) -> _ThreadRoutedAttemptSink | None:
    binder = getattr(provider, "bind_attempt_sink", None)
    if not callable(binder):
        return None
    with _PROVIDER_SINK_ROUTERS_LOCK:
        try:
            router = _PROVIDER_SINK_ROUTERS.get(provider)
        except TypeError:
            pid = id(provider)
            entry = _UNHASHABLE_PROVIDER_ROUTERS.get(pid)
            router = None
            if entry is not None:
                entry_ref, entry_router = entry
                entry_obj = (
                    entry_ref()
                    if isinstance(entry_ref, weakref.ReferenceType)
                    else entry_ref
                )
                if entry_obj is provider:
                    router = entry_router
            if router is None:
                router = _ThreadRoutedAttemptSink()
                try:
                    ref: Any = weakref.ref(
                        provider,
                        lambda _r, k=pid: _UNHASHABLE_PROVIDER_ROUTERS.pop(
                            k, None
                        ),
                    )
                except TypeError:
                    ref = provider
                _UNHASHABLE_PROVIDER_ROUTERS[pid] = (ref, router)
        else:
            if router is None:
                router = _ThreadRoutedAttemptSink()
                _PROVIDER_SINK_ROUTERS[provider] = router
        router.set_default_sink(sink)
        binding = getattr(provider, "_attempt_binding", None)
        if binding is None or getattr(binding, "emit", None) is not router:
            binder(emit=router, next_id=router.next_id, deadline=router.deadline)
        return router


class SubagentSemanticBudget:
    """Share call limits across one root and cache verdicts by caller-supplied key."""

    def __init__(self, *, max_calls: int = 6, max_inflight: int = 2) -> None:
        self._max_calls = max_calls
        self._max_inflight = max_inflight
        self._calls_used = 0
        self._inflight = 0
        self._inflight_ids: set[str] = set()
        self._cache: dict[str, tuple[bool, str]] = {}
        self._lock = threading.Lock()

    @property
    def calls_used(self) -> int:
        with self._lock:
            return self._calls_used

    @property
    def inflight(self) -> int:
        with self._lock:
            return self._inflight

    @property
    def max_calls(self) -> int:
        return self._max_calls

    @property
    def max_inflight(self) -> int:
        return self._max_inflight

    def try_reserve(
        self, call_id: str | None, *, cache_key: str | None = None
    ) -> tuple[str, tuple[bool, str] | None]:
        key = cache_key if cache_key else call_id
        with self._lock:
            if key and key in self._cache:
                return "cached", self._cache[key]
            if (
                key in self._inflight_ids
                or self._calls_used >= self._max_calls
                or self._inflight >= self._max_inflight
            ):
                return "denied", None
            self._calls_used += 1
            self._inflight += 1
            if key is not None:
                self._inflight_ids.add(key)
            return "reserved", None

    def complete(
        self,
        call_id: str | None,
        result: tuple[bool, str] | None,
        *,
        cache_result: bool = True,
        cache_key: str | None = None,
    ) -> None:
        key = cache_key if cache_key else call_id
        with self._lock:
            if key is not None:
                if key not in self._inflight_ids:
                    return
                self._inflight_ids.remove(key)
                if cache_result and key and result is not None:
                    self._cache[key] = result
            elif self._inflight == len(self._inflight_ids):
                return
            self._inflight -= 1


@dataclass(frozen=True)
class SemanticRuntime:
    """One explicitly supplied semantic bundle for a single governed scope.

    ``deadline`` returns an absolute monotonic second.  ``emit`` receives one
    C12-shaped mapping per attempt revision.  ``next_id`` supplies the shared
    identity that nested transport retries draw from.  ``test_only`` marks a
    synthetic bundle; it relaxes nothing about model availability and only
    documents that no production attempt sink is attached.  ``step_timeout_s``
    optionally bounds one logical step below the outer run deadline.
    """

    intent_provider: Any | None
    f6_client: Any | None
    intent_model: str | None
    f6_model: str | None
    revision: str
    deadline: Callable[[], float]
    emit: Callable[[Mapping[str, object]], None]
    next_id: Callable[[], str]
    test_only: bool = False
    step_timeout_s: float | None = field(default=None, kw_only=True)
    subagent_semantic_budget: SubagentSemanticBudget | None = field(
        default=None, kw_only=True
    )

    def build_governor(
        self,
        *,
        scope: Scope,
        arm: AblationArm,
        context: DirectGraphContext,
        capabilities: frozenset[str],
        semantic: "SemanticRuntime | None" = None,
        ledger: TrajectoryLedger,
        audit_path: Path,
        policy_config: OnlinePolicyConfig | None = None,
    ) -> OnlineGovernor:
        """Build a governor using this bundle unless one is given explicitly."""

        return build_governor(
            scope=scope,
            arm=arm,
            context=context,
            capabilities=capabilities,
            semantic=self if semantic is None else semantic,
            ledger=ledger,
            audit_path=audit_path,
            policy_config=policy_config,
        )


def policy_digest(policy: OnlinePolicyConfig) -> str:
    """Stable SHA-256 digest of the canonical policy configuration."""

    encoded = json.dumps(
        policy.canonical_policy_payload(),
        sort_keys=True,
        ensure_ascii=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def default_governance_template_digest() -> str:
    """Deterministic SHA-256 digest of the governance prompt templates."""

    from src.engine.detection.redundancy import online_policy

    return online_policy.governance_template_set_digest()


def protocol_digest(
    scope: Scope,
    *,
    capabilities: frozenset[str] = frozenset(),
    prompt_version: str = PROMPT_VERSION_F6,
    governance_prompt_version: str = GOVERNANCE_PROMPT_VERSION,
    governance_template_digest: str | None = None,
) -> str:
    """Stable SHA-256 digest of the scope, host capabilities, and prompts."""

    gov_digest = governance_template_digest or default_governance_template_digest()
    payload: dict[str, Any] = {
        "scope": list(scope),
        "capabilities": sorted(capabilities),
        "prompt_version": str(prompt_version),
        "f6_prompt_version": str(prompt_version),
        "governance_prompt_version": str(governance_prompt_version),
        "governance_template_digest": str(gov_digest),
    }
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def protocol_digest_inputs(policy: Any) -> dict[str, str | None]:
    """The prompt identity a governor built from ``policy`` puts in its protocol digest."""

    return {
        "governance_prompt_version": (
            getattr(policy, "governance_prompt_version", None)
            or getattr(policy, "template_version", None)
            or GOVERNANCE_PROMPT_VERSION
        ),
        "governance_template_digest": getattr(
            policy, "governance_template_digest", None
        ),
    }


def config_digest(
    scope: Scope,
    policy: OnlinePolicyConfig,
    *,
    governance_prompt_version: str | None = None,
    governance_template_digest: str | None = None,
) -> str:
    """A stable digest of the scope, policy configuration, and prompt versions."""

    gov_ver = (
        governance_prompt_version
        or getattr(policy, "governance_prompt_version", None)
        or getattr(policy, "template_version", None)
        or GOVERNANCE_PROMPT_VERSION
    )
    gov_digest = (
        governance_template_digest
        or getattr(policy, "governance_template_digest", None)
        or default_governance_template_digest()
    )
    payload: dict[str, Any] = {
        "scope": list(scope),
        "policy": policy.canonical_policy_payload(),
        "policy_digest": policy_digest(policy),
        "prompt_version": PROMPT_VERSION_F6,
        "f6_prompt_version": PROMPT_VERSION_F6,
        "governance_prompt_version": str(gov_ver),
        "governance_template_digest": str(gov_digest),
    }
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _validate_scope(scope: object) -> Scope:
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


def _validate_ledger(ledger: object, scope: Scope) -> None:
    if ledger is None:
        raise ValueError("invalid_ledger")
    if not hasattr(ledger, "raw_usages") and not callable(
        getattr(ledger, "record_usage", None)
    ):
        raise ValueError("invalid_ledger")
    owner = getattr(ledger, "scope", None)
    if owner is not None and tuple(owner) != tuple(scope):
        raise ValueError("ledger_scope_mismatch")
    session_owner = getattr(ledger, "session_id", None)
    if session_owner not in (None, "") and str(session_owner) != scope[2]:
        raise ValueError("ledger_scope_mismatch")


def _transport_observable(obj: object) -> bool:
    if callable(getattr(obj, "bind_attempt_sink", None)):
        return True
    return hasattr(obj, "transport") or hasattr(obj, "_transport")


def _reported_model(obj: object) -> object:
    return (
        getattr(obj, "_model", None)
        or getattr(obj, "model_id", None)
        or getattr(obj, "model", None)
    )


def _model_is_real(model: object) -> bool:
    return (
        isinstance(model, str)
        and bool(model.strip())
        and model.strip() != PROVISIONAL_DEFAULT
    )


def _require_intent(runtime: SemanticRuntime) -> None:
    provider = runtime.intent_provider
    if provider is None:
        raise ValueError(_CAPABILITY_UNAVAILABLE)
    if not bool(getattr(provider, "is_available", False)):
        raise ValueError(_CAPABILITY_UNAVAILABLE)
    if not _model_is_real(runtime.intent_model):
        raise ValueError(_CAPABILITY_UNAVAILABLE)
    reported = _reported_model(provider)
    if reported is not None and str(reported) != str(runtime.intent_model):
        raise ValueError(_CAPABILITY_UNAVAILABLE)
    if not _transport_observable(provider) and not runtime.test_only:
        raise ValueError(_CAPABILITY_UNAVAILABLE)


def _require_f6(runtime: SemanticRuntime) -> None:
    client = runtime.f6_client
    if client is None:
        raise ValueError(_CAPABILITY_UNAVAILABLE)
    if not _model_is_real(runtime.f6_model):
        raise ValueError(_CAPABILITY_UNAVAILABLE)
    if not (
        callable(client)
        or callable(getattr(client, "verify_json", None))
        or callable(getattr(client, "verify", None))
    ):
        raise ValueError(_CAPABILITY_UNAVAILABLE)
    reported = _reported_model(client)
    if reported is not None and str(reported) != str(runtime.f6_model):
        raise ValueError(_CAPABILITY_UNAVAILABLE)
    if not _transport_observable(client) and not runtime.test_only:
        raise ValueError(_CAPABILITY_UNAVAILABLE)


def build_governor(
    *,
    scope: Scope,
    arm: AblationArm,
    context: DirectGraphContext,
    capabilities: frozenset[str],
    semantic: SemanticRuntime | None,
    ledger: TrajectoryLedger,
    audit_path: Path,
    policy_config: OnlinePolicyConfig | None = None,
    intent_budget: RunIntentBudget | None = None,
    semantic_evidence_path: Path | None = None,
    semantic_evidence_sink: Callable[[Mapping[str, Any]], None] | None = None,
    high_risk_budget_reserve: int | None = None,
) -> OnlineGovernor:
    """Construct the session and governor for exactly one ablation arm.

    Detection tiers are checked before procurement: the arm decides which
    semantic capability is mandatory, then the bundle is checked for a real
    provider/client, a real model id that matches it, and an observable
    transport.  Passive arms (VANILLA, EMPTY_PLUGIN) need neither tier and may
    pass ``semantic=None``.
    """

    scope = _validate_scope(scope)
    if not isinstance(arm, AblationArm):
        raise ValueError("invalid_arm")
    if not isinstance(capabilities, frozenset):
        capabilities = frozenset(capabilities or ())
    _validate_ledger(ledger, scope)
    audit_path = Path(audit_path)
    if audit_path.name == "":
        raise ValueError("invalid_audit_path")

    if semantic is None:
        if arm not in _PASSIVE_ARMS:
            raise ValueError(_CAPABILITY_UNAVAILABLE)
    elif (
        not isinstance(semantic.revision, str)
        or semantic.revision != POLICY_REVISION
    ):
        raise ValueError("revision_mismatch")

    intent_model = (
        semantic.intent_model
        if semantic is not None and _model_is_real(semantic.intent_model)
        else INTENT_MODEL_ID
    )
    f6_model = (
        semantic.f6_model
        if semantic is not None and _model_is_real(semantic.f6_model)
        else F6_MODEL_ID
    )
    if policy_config is not None:
        if not isinstance(policy_config, OnlinePolicyConfig):
            raise ValueError("invalid_policy_config")
        if policy_config.ablation_arm is not arm:
            raise ValueError("ablation_arm_mismatch")
        if policy_config.policy_revision != POLICY_REVISION:
            raise ValueError("revision_mismatch")
        policy = policy_config
    else:
        policy = OnlinePolicyConfig(
            policy_revision=POLICY_REVISION,
            ablation_arm=arm,
            intent_model=str(intent_model),
            f6_semantic_model=str(f6_model),
            enable_f6_online=True,
        )
    if policy.is_balance_enabled():
        if (
            policy.retry_release_rule is RetryReleaseRule.FIRST_GENUINE_RETRY
            and policy.balance_persistence_limit != 2
        ):
            raise ValueError("unsupported_retry_release_rule_in_stage0")
        if (
            policy.retry_release_rule is RetryReleaseRule.LEGACY_THIRD_ATTEMPT
            and policy.balance_persistence_limit != 3
        ):
            raise ValueError("unsupported_balance_persistence_limit_in_stage0")

    needs_intent = arm not in (_PASSIVE_ARMS | {AblationArm.NO_INTENT})
    needs_f6_llm = (
        arm not in (_PASSIVE_ARMS | {AblationArm.NO_INEFF})
        and policy.should_run_f6_llm_verifier()
    )
    staged_needs_f6 = (
        bool(getattr(policy, "enable_staged_behavior_governance", False))
        and bool(getattr(policy, "staged_enable_semantic", True))
        and not bool(getattr(policy, "staged_placebo_mode", False))
    )
    needs_f6_client = needs_f6_llm or (
        arm not in (_PASSIVE_ARMS | {AblationArm.NO_INTENT})
        and (
            bool(getattr(policy, "enable_exploration_drift_semantic", False))
            or staged_needs_f6
        )
    )
    if needs_intent:
        assert semantic is not None
        _require_intent(semantic)
    if needs_f6_client:
        assert semantic is not None
        _require_f6(semantic)

    effective_budget = _budget_for_runtime(
        semantic,
        limit=policy.max_intent_llm_calls_per_run,
        explicit=intent_budget,
        run_identity=(scope[0], scope[1]),
    )
    provider_sink_metered = bool(
        needs_intent
        and semantic is not None
        and callable(getattr(semantic.intent_provider, "bind_attempt_sink", None))
    )
    sink: _AttemptSink | None = None
    intent_sink_router: _ThreadRoutedAttemptSink | None = None
    f6_sink_router: _ThreadRoutedAttemptSink | None = None
    if semantic is not None:
        sink = _AttemptSink(
            run_id=scope[1],
            actor_id=scope[3],
            emit=semantic.emit,
            intent_budget=effective_budget,
            deadline=semantic.deadline,
        )
        if needs_intent:
            intent_sink_router = _bind_routed_attempt_sink(
                semantic.intent_provider, sink
            )
        if needs_f6_client:
            f6_sink_router = _bind_routed_attempt_sink(
                semantic.f6_client, sink
            )
    if needs_intent:
        assert semantic is not None
        budgeted_provider = _BudgetedIntentProvider(
            semantic.intent_provider,
            budget=effective_budget,
            sink_metered=provider_sink_metered,
            attempt_sink=sink,
            sink_router=intent_sink_router,
        )
        detector = RQ1Detector(
            budgeted_provider,
            mode="full",
            online_diagnostics=True,
        )
    else:
        detector = RQ1Detector(mode="structure-only")

    raw_task_id = getattr(ledger, "task_id", None)
    if high_risk_budget_reserve is not None:
        effective_reserve = max(0, int(high_risk_budget_reserve))
    else:
        policy_reserve = getattr(
            policy, "intent_high_risk_budget_reserve", None
        )
        if policy_reserve is not None:
            effective_reserve = max(0, int(policy_reserve))
        else:
            effective_reserve = min(
                DEFAULT_HIGH_RISK_BUDGET_RESERVE,
                max(0, int(policy.max_intent_llm_calls_per_run) // 4),
            )

    session = OnlineDetectionSession(
        context,
        session_id=scope[2],
        policy=policy,
        detector=detector,
        high_risk_budget_reserve=effective_reserve,
        task_id=raw_task_id,
    )
    session._scope = scope
    if isinstance(raw_task_id, str) and raw_task_id.strip():
        session.set_task_scope(raw_task_id.strip())
    session._intent_budget = effective_budget
    session._budgeted_intent_provider = (
        budgeted_provider if needs_intent else None
    )
    session._semantic_evidence_path = (
        Path(semantic_evidence_path) if semantic_evidence_path is not None else None
    )
    session._semantic_evidence_sink = semantic_evidence_sink
    session.attach_semantics(None if arm in _PASSIVE_ARMS else semantic)
    session._config_digest = config_digest(scope, policy)

    if semantic is not None:
        session._attempt_sink = sink
        session._f6_sink_router = f6_sink_router

    governor = OnlineGovernor(
        session,
        policy=policy,
        host_capabilities=capabilities,
        balance=LightweightBalanceLoop(),
        ledger=ledger,
        audit_jsonl_path=audit_path,
        scope=scope,
    )
    if _is_v30_policy(policy):
        governor._staged_levers = build_v30_staged_lever_engine(policy)
    governor._config_digest = session._config_digest
    governor._policy_digest = policy_digest(policy)
    governor._protocol_digest = protocol_digest(
        scope,
        capabilities=capabilities,
        **protocol_digest_inputs(policy),
    )
    return governor


__all__ = [
    "BudgetReservation",
    "DEFAULT_HIGH_RISK_BUDGET_RESERVE",
    "DEFAULT_V30_TUNING",
    "F6_MODEL_ID",
    "GOVERNANCE_PROMPT_VERSION",
    "GOVERNANCE_TEMPLATE_VERSION_V3",
    "GOVERNANCE_TEMPLATE_VERSION_V30",
    "INTENT_MODEL_ID",
    "IntentBudgetExhaustedError",
    "POLICY_REVISION",
    "PROMPT_VERSION_F6",
    "ROLE_F6",
    "ROLE_INTENT",
    "RunIntentBudget",
    "STAGE2_ARM_PRESETS",
    "V30SavingsTuning",
    "W1_DEFAULT_MAX_INTENT_LLM_CALLS_PER_RUN",
    "W1_DEFAULT_PROMPT_STYLE",
    "W1_MATURE_V30_ACTIONS",
    "W1_V30_EDIT_STALL_MIN_STEPS",
    "W1_V30_EXPLORE_CALL_FLOOR",
    "W1_V30_EXPLORE_STEP_FLOOR",
    "W1_V30_FOLD_THRESHOLD_CHARS",
    "W1_V30_SUBAGENT_F3_MAX_CHARS",
    "W1_V30_SUBAGENT_F3_MAX_PATHS",
    "Scope",
    "SemanticRuntime",
    "SubagentSemanticBudget",
    "build_governor",
    "build_stage25_policy",
    "build_v30_staged_lever_engine",
    "config_digest",
    "default_governance_template_digest",
    "normalize_usage",
    "policy_digest",
    "protocol_digest",
    "stage2_policy_for_arm",
]
