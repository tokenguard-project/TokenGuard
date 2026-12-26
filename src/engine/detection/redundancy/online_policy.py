"""Declarative online intervention policy for RQ4.

The online layer consumes detector hits and decides *whether* and *how* to act.
It is deliberately separate from detection: every hit is first normalised onto
the paper's 13 small types, then a run-level, immutable policy config maps the
small type and the host's capabilities onto one intervention action.

Three rules shape the design:

* One policy key per small type.  The online layer keeps the paper's 13
  source keys; the three intent-drift codes (``E.1``/``E.2``/``E.3``) are
  separate policy keys and are never collapsed onto a shared family letter.
* Pre-execution switches run before detectors.  The vanilla and detector-off
  ablation arms must not spend a detector call (or an LLM request) just to
  discard the result, so callers ask ``should_run_*`` first.
* Delivery payloads are their own carrier.  The legacy ``InterventionTarget``
  only knows three product categories, so online delivery never reuses it.

Nothing here performs I/O; it is pure policy arithmetic over detector output.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum
from types import MappingProxyType
from typing import Any, Literal

from src.engine.evaluation.units import SUBTYPE_TO_TIER, taxonomy_variant

# Appendix-D paper ids mapped onto the source keys used by the offline
# taxonomy (H/tables/appendixD_id_mapping_13.csv:2-16).  A.2/3.6
# (``reuse_missed``) and F.5/3.4 (``ask_findable``) are deliberately absent:
# they are governed offline, never by the online policy.
PAPER_TO_SOURCE: Mapping[str, str] = MappingProxyType({
    "1.1": "A.1",
    "1.2": "B.1",
    "1.3": "C.1",
    "1.4": "C.2",
    "1.5": "D.1",
    "2.1": "E.1",
    "2.2": "E.2",
    "2.3": "E.3",
    "3.1": "F.4",
    "3.2": "F.2",
    "3.3": "F.6",
    "3.5": "F.1",
    "3.7": "F.3",
})
SOURCE_TO_PAPER: Mapping[str, str] = MappingProxyType({
    source: paper for paper, source in PAPER_TO_SOURCE.items()
})

# Versioned taxonomy namespaces (docs/rq4/protocols/01-taxonomy-and-id-bridge.md).
# The legacy ``1210`` / appendixD mapping is kept byte-identical for historical
# logs; PR #185 deliberately swaps the three intent-drift paper ids.  A bare
# ``2.x`` code may only be interpreted with an explicit namespace.
TAXONOMY_NAMESPACE_LEGACY_1210: Mapping[str, str] = MappingProxyType(
    dict(PAPER_TO_SOURCE)
)
TAXONOMY_NAMESPACE_PR185: Mapping[str, str] = MappingProxyType({
    "1.1": "A.1",
    "1.2": "B.1",
    "1.3": "C.1",
    "1.4": "C.2",
    "1.5": "D.1",
    "2.1": "E.3",
    "2.2": "E.1",
    "2.3": "E.2",
    "3.1": "F.4",
    "3.2": "F.2",
    "3.3": "F.6",
    "3.5": "F.1",
    "3.7": "F.3",
})

_LEGACY_NAMESPACE_ALIASES: frozenset[str] = frozenset({
    "legacy_1210",
    "1210",
    "appendixD",
})
_SOURCE_KEY_NAMESPACE: frozenset[str] = frozenset({"source_key"})


def resolve_source_key(code: str, *, namespace: str = "source_key") -> str | None:
    """Resolve *code* inside one explicit taxonomy namespace.

    ``source_key`` accepts only the 13 active source keys (``A.1`` .. ``F.6``),
    ``legacy_1210`` (aliases ``1210`` / ``appendixD``) accepts the historical
    appendix-D paper ids, and ``pr185`` accepts the PR #185 taxonomy ids.  A
    bare ``2.x`` code is never guessed across versions; unknown codes return
    ``None`` and an unknown namespace raises ``ValueError``.
    """

    if not isinstance(namespace, str):
        raise ValueError("invalid_namespace")
    if namespace in _SOURCE_KEY_NAMESPACE:
        if not isinstance(code, str):
            return None
        return code if code in SOURCE_TO_PAPER else None
    if namespace in _LEGACY_NAMESPACE_ALIASES:
        if not isinstance(code, str):
            return None
        return TAXONOMY_NAMESPACE_LEGACY_1210.get(code)
    if namespace == "pr185":
        if not isinstance(code, str):
            return None
        return TAXONOMY_NAMESPACE_PR185.get(code)
    raise ValueError("invalid_namespace")

# The paper's 13 active source keys are exactly the reverse mapping's keys.
ACTIVE_SUBTYPES: frozenset[str] = frozenset(SOURCE_TO_PAPER)

# Empirical subtypes the paper excludes from tool-automated governance.
EXCLUDED_EMPIRICAL_SUBTYPES: frozenset[str] = frozenset({"3.4", "3.6"})

# Fine source keys, paper ids and kind roots the online layer never governs.
_EXCLUDED_TOKENS: frozenset[str] = frozenset({
    "A.2", "3.6", "reuse_missed",
    "F.5", "3.4", "ask_findable",
})


class BehaviorMajorClass(str, Enum):
    REDUNDANCY = "redundancy"
    INTENT_DRIFT = "intent_drift"
    LOW_EFFICIENCY = "low_efficiency"


class InterventionAction(str, Enum):
    BLOCK_PRE = "block_pre"
    CANCEL_IN_FLIGHT = "cancel_in_flight"
    REMIND_POST = "remind_post"
    GUIDE_POST = "guide_post"
    OBSERVE_ONLY = "observe_only"


class AblationArm(str, Enum):
    FULL = "full"
    VANILLA = "vanilla"
    EMPTY_PLUGIN = "empty_plugin"
    NO_BLOCK = "no_block"
    NO_REMIND = "no_remind"
    NO_BALANCE = "no_balance"
    NO_INTENT = "no_intent"
    NO_INEFF = "no_ineff"


_PASSIVE_ARMS: frozenset[AblationArm] = frozenset(
    {AblationArm.VANILLA, AblationArm.EMPTY_PLUGIN}
)


class RetryReleaseRule(str, Enum):
    """Balance retry-release policy caliber (Robin #1)."""

    FIRST_GENUINE_RETRY = "first_genuine_retry"
    LEGACY_THIRD_ATTEMPT = "legacy_third_attempt"


def parse_arm(
    raw: str | None, *, require_explicit: bool = False
) -> AblationArm:
    """Parse one ablation arm name, defaulting to FULL only when allowed.

    The legal spellings are exactly the eight enum values.  Empty strings,
    surrounding whitespace, the hyphenated ``no-block`` form and every unknown
    name raise ``ValueError("invalid_arm")`` instead of silently re-enabling
    blocking through a FULL fallback.  When ``require_explicit=True``, ``None``
    is also rejected with ``ValueError``.
    """

    if raw is None:
        if require_explicit:
            raise ValueError("invalid_arm: explicit arm required")
        return AblationArm.FULL
    if isinstance(raw, str):
        for arm in AblationArm:
            if raw == arm.value:
                return arm
    raise ValueError("invalid_arm")


#: The four stages at which the online policy may act.
Stage4 = Literal["pre", "post", "reply", "turn_end"]

_STAGES: frozenset[str] = frozenset({"pre", "post", "reply", "turn_end"})


_TIER_TO_MAJOR = MappingProxyType({
    "冗余": BehaviorMajorClass.REDUNDANCY,
    "意图漂移": BehaviorMajorClass.INTENT_DRIFT,
    "低效": BehaviorMajorClass.LOW_EFFICIENCY,
})

_BLOCKING_ACTIONS = frozenset({
    InterventionAction.BLOCK_PRE,
    InterventionAction.CANCEL_IN_FLIGHT,
})
_REMINDING_ACTIONS = frozenset({
    InterventionAction.REMIND_POST,
    InterventionAction.GUIDE_POST,
})
#: A no-block run may still say something, but never deny or cancel.
_NO_BLOCK_FALLBACKS = frozenset({
    InterventionAction.REMIND_POST,
    InterventionAction.GUIDE_POST,
    InterventionAction.OBSERVE_ONLY,
})


@dataclass(frozen=True)
class NormalizedSubtype:
    """A detector hit mapped onto one active policy small type."""

    policy_subtype: str          # one of ACTIVE_SUBTYPES, e.g. "A.1", "E.2"
    raw_subtype: str             # the fine source key, e.g. "E.2", "A.1"
    major_class: BehaviorMajorClass

    @property
    def paper_id(self) -> str:
        """The appendix-D paper identifier for this hit (read-only)."""

        return SOURCE_TO_PAPER[self.policy_subtype]


def _classify_subtype(subtype: str) -> NormalizedSubtype | None:
    """Map an active source key or its paper id onto a policy small type.

    ``policy_subtype`` and ``raw_subtype`` both carry the fine source key so
    reporting stays in the offline vocabulary; only the 13 active source keys
    (``A.1`` ... ``F.3``) and their paper ids (``1.1`` ... ``3.7``) are
    accepted.  Family letters, excluded codes and foreign values are ``None``.
    """

    if not isinstance(subtype, str):
        return None
    source = PAPER_TO_SOURCE.get(subtype, subtype)
    if source not in SOURCE_TO_PAPER:
        return None
    major_class = _TIER_TO_MAJOR.get(SUBTYPE_TO_TIER.get(source))
    if major_class is None:
        return None
    return NormalizedSubtype(
        policy_subtype=source,
        raw_subtype=source,
        major_class=major_class,
    )


def _is_excluded_token(token: str | None) -> bool:
    """True when *token* names an offline-only subtype, version suffix aside."""

    if token is None:
        return False
    return token in _EXCLUDED_TOKENS or token.split(":", 1)[0] in _EXCLUDED_TOKENS


def _from_kind(
    *,
    kind: str,
    decided_by: str | None,
    rationale: str | None,
    action_class: str | None,
) -> NormalizedSubtype | None:
    """Resolve a present ``kind`` through the shared taxonomy, strictly."""

    variant = taxonomy_variant(
        layer=decided_by,
        kind=kind,
        action_class=action_class,
        rationale=rationale,
    )
    # ``taxonomy_variant`` guesses E.1 for *any* unresolved llm hit.  Online
    # must not inherit that guess: only the explicit intent kinds (which are in
    # the taxonomy's fixed table) may reach the E family.
    if variant == "E.1" and kind != "intent_beyond:v1":
        return None
    return _classify_subtype(variant) if variant is not None else None


def normalize_hit_to_subtype(
    *,
    kind: str | None = None,
    category: str | None = None,
    decided_by: str | None = None,
    rationale: str | None = None,
    action_class: str | None = None,
    subtype_override: str | None = None,
) -> NormalizedSubtype | None:
    """Map one detector hit onto a policy small type, or ``None`` if unknown.

    The agent layer is rejected first.  Any explicit trace of an offline-only
    subtype (A.2/3.6/``reuse_missed`` or F.5/3.4/``ask_findable``) isolates the
    hit before it can compete, no matter what other fields say.  Codes are
    strings: non-strings, empty codes, the bare ``E`` family, unknown aliases
    and two conflicting explicit values all return ``None``.  Rule1/repeat_read
    hits without a ``kind`` are compatible with ``A.1``; a present
    ``blind_retry`` kind still wins over that fallback.
    """

    # The agent layer escalates outside the paper's 13 governed types.
    if decided_by == "agent":
        return None

    # Foreign payloads must never reach the taxonomy: codes are strings, never
    # numbers, and an empty code is not a subtype.
    for token in (kind, category, decided_by, rationale, action_class, subtype_override):
        if token is not None and not isinstance(token, str):
            return None
    if kind is not None and not kind.strip():
        return None
    if subtype_override is not None and not subtype_override.strip():
        return None

    # Any explicit trace of an excluded subtype wins over everything else.
    for token in (kind, category, subtype_override):
        if _is_excluded_token(token):
            return None

    kind_hit: NormalizedSubtype | None = None
    if kind is not None:
        kind_hit = _from_kind(
            kind=kind,
            decided_by=decided_by,
            rationale=rationale,
            action_class=action_class,
        )
        # An explicit kind is authoritative: if it cannot be resolved, an
        # override must not paper over an unknown alias.
        if kind_hit is None:
            return None
    elif decided_by == "rule1" or category == "repeat_read":
        # Rule① re-reads carry no kind; the paper's A.1 is their home.
        kind_hit = _classify_subtype("A.1")

    if subtype_override is None:
        return kind_hit

    override_hit = _classify_subtype(subtype_override)
    if override_hit is None:
        return None
    if kind_hit is not None and kind_hit.policy_subtype != override_hit.policy_subtype:
        # Two explicit values disagree: isolate rather than pick a winner.
        return None
    return override_hit


PROVISIONAL_DEFAULT_ACTIONS: Mapping[str, InterventionAction] = MappingProxyType({
    # Redundancy: block provable repeats before the call runs; D.1 only reminds.
    "A.1": InterventionAction.BLOCK_PRE,
    "B.1": InterventionAction.BLOCK_PRE,
    "C.1": InterventionAction.BLOCK_PRE,
    "C.2": InterventionAction.BLOCK_PRE,
    "D.1": InterventionAction.REMIND_POST,
    # Intent drift is a post-reply reminder; its three codes stay separate.
    "E.1": InterventionAction.REMIND_POST,
    "E.2": InterventionAction.REMIND_POST,
    "E.3": InterventionAction.REMIND_POST,
    # Low efficiency: guide the next step, never block it.
    "F.1": InterventionAction.GUIDE_POST,
    "F.2": InterventionAction.GUIDE_POST,
    "F.3": InterventionAction.GUIDE_POST,
    "F.4": InterventionAction.GUIDE_POST,
    "F.6": InterventionAction.GUIDE_POST,
})

# Stage 2 default action table: upgrades explicit user constraint violations
# (E.2: old 15-class id 2.2, new class id 2.3) to conditional BLOCK_PRE backed
# by independent user-prompt prohibition proof; non-mechanical or content-level
# constraints degrade safely to REMIND_POST inside OnlineGovernor.
STAGE2_DEFAULT_ACTIONS: Mapping[str, InterventionAction] = MappingProxyType({
    **PROVISIONAL_DEFAULT_ACTIONS,
    "E.2": InterventionAction.BLOCK_PRE,
})

PreIntentGateMode = Literal[
    "always", "first_or_mutating", "mutating_only", "scoped_zero_cost"
]
_PRE_INTENT_GATE_MODES: frozenset[str] = frozenset(
    {"always", "first_or_mutating", "mutating_only", "scoped_zero_cost"}
)
F4GuidanceMode = Literal["legacy", "v3_anchored", "silent"]
_F4_GUIDANCE_MODES: frozenset[str] = frozenset(
    {"legacy", "v3_anchored", "silent"}
)
BalanceReceiptCountMode = Literal["legacy_all", "host_aware_receipt"]
_BALANCE_RECEIPT_COUNT_MODES: frozenset[str] = frozenset(
    {"legacy_all", "host_aware_receipt"}
)
StrategyMode = Literal[
    "differentiated",
    "uniform_remind",
    "uniform_block",
    "uniform_escalate",
]
_STRATEGY_MODES: frozenset[str] = frozenset(
    {"differentiated", "uniform_remind", "uniform_block", "uniform_escalate"}
)
_MAX_POST_PROMPT_CHARS = 160
_MAX_CONCRETE_HINT_CHARS = 80
#: Internal subtype / paper code leak guard for optional concrete hints (C48).
_INTERNAL_CODE_RE = re.compile(
    r"\b(?:[A-F]\.[1-6]|1\.[1-5]|2\.[1-3]|3\.[1-7])\b",
    re.IGNORECASE,
)

#: Independent governance template version (ISSUE-04 / P1-07).  Any wording
#: edit must bump this string and is reflected by ``governance_template_set_digest``.
GOVERNANCE_TEMPLATE_VERSION: str = "gov-tpl-v2"
#: TokenGuard-v3 conflict-free template identity (used by W1-V3 presets).
GOVERNANCE_TEMPLATE_VERSION_V3: str = "gov-tpl-v3"
GOVERNANCE_TEMPLATE_VERSION_V26: str = "gov-tpl-v26"
GOVERNANCE_TEMPLATE_VERSION_V27: str = "gov-tpl-v27"
GOVERNANCE_TEMPLATE_VERSION_V28: str = "gov-tpl-v28"
GOVERNANCE_TEMPLATE_VERSION_V29: str = "gov-tpl-v29"
GOVERNANCE_TEMPLATE_VERSION_V30: str = "gov-tpl-v30"

PromptStyle = Literal["direct_action", "explicit_no_recheck"]
_PROMPT_STYLES: frozenset[str] = frozenset(
    {"direct_action", "explicit_no_recheck"}
)


class ExecutionState(str, Enum):
    """The five explicit execution states of the online renderer."""

    BLOCKED_PRE = "blocked_pre"
    PRE_ADVISORY = "pre_advisory"
    POST_COMPLETE = "post_complete"
    POST_FAILED_OR_TRUNCATED = "post_failed_or_truncated"
    REPLY_OR_STOP = "reply_or_stop"


def _template_table_payload(table: Mapping[Any, Any]) -> dict[str, str]:
    return {
        str(getattr(key, "value", key)): str(value)
        for key, value in sorted(
            table.items(), key=lambda item: str(getattr(item[0], "value", item[0]))
        )
    }


def _governance_template_payload() -> dict[str, Any]:
    return {
        "template_version": GOVERNANCE_TEMPLATE_VERSION,
        "subtype_descriptions": _template_table_payload(_SUBTYPE_DESCRIPTIONS),
        "guide_actions": _template_table_payload(_GUIDE_ACTIONS),
        "guide_fallback": _GUIDE_FALLBACK,
        "blocked_pre_templates": _template_table_payload(_BLOCKED_PRE_TEMPLATES),
        "pre_advisory_templates": _template_table_payload(
            _PRE_ADVISORY_TEMPLATES
        ),
        "post_complete_templates": _template_table_payload(
            _POST_COMPLETE_TEMPLATES
        ),
        "post_failed_or_truncated_templates": _template_table_payload(
            _POST_FAILED_OR_TRUNCATED_TEMPLATES
        ),
        "reply_or_stop_templates": _template_table_payload(
            _REPLY_OR_STOP_TEMPLATES
        ),
        "state_hint_templates": {
            state: _template_table_payload(table)
            for state, table in sorted(_STATE_HINT_TEMPLATES.items())
        },
        "short_fallback_templates": {
            state: _template_table_payload(table)
            for state, table in sorted(_SHORT_FALLBACK_TEMPLATES.items())
        },
        "prompt_style_tails": {
            group: _template_table_payload(table)
            for group, table in sorted(_PROMPT_STYLE_TAILS.items())
        },
        "second_denial_correction": _SECOND_DENIAL_CORRECTION,
        "max_post_prompt_chars": _MAX_POST_PROMPT_CHARS,
    }


def governance_template_set_digest() -> str:
    """Deterministic SHA-256 over every actual governance template table."""

    encoded = json.dumps(
        _governance_template_payload(),
        sort_keys=True,
        ensure_ascii=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def verified_template_set_digest() -> str:
    """Digest of the base tables plus the V26 wording that overlays them."""

    encoded = json.dumps(
        [
            governance_template_set_digest(),
            {
                state: _template_table_payload(table)
                for state, table in sorted(_VERIFIED_TEMPLATES.items())
            },
            {
                state: _template_table_payload(table)
                for state, table in sorted(_VERIFIED_HINT_TEMPLATES.items())
            },
        ],
        sort_keys=True,
        ensure_ascii=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def render_digest(message: str) -> str:
    """SHA-256 hex digest of one rendered message."""

    if not isinstance(message, str):
        raise ValueError("invalid_message")
    return hashlib.sha256(message.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class OnlinePolicyConfig:
    """One run's fixed policy.  Treated as immutable for the whole run."""

    policy_revision: str = "rq4-v1.1-provisional"
    ablation_arm: AblationArm = AblationArm.FULL
    subtype_actions: Mapping[str, InterventionAction] = field(
        default_factory=lambda: PROVISIONAL_DEFAULT_ACTIONS
    )
    intent_model: str = "PROVISIONAL_DEFAULT"
    f6_semantic_model: str = "PROVISIONAL_DEFAULT"
    # Deprecated compatibility knob: retained so older callers keep
    # constructing, but F.5 is an offline-only type and this flag must never
    # bring it online.  Scheduling (C3) ignores it.
    enable_f5_online: bool = False
    enable_f6_online: bool = True
    enable_f6_online_llm: bool = False
    no_block_fallback: InterventionAction = InterventionAction.REMIND_POST
    retry_release_rule: RetryReleaseRule = RetryReleaseRule.LEGACY_THIRD_ATTEMPT
    balance_persistence_limit: int = 3
    semantic_block_requires_structural_match: bool = True
    pre_intent_gate_mode: PreIntentGateMode = "first_or_mutating"
    max_intent_llm_calls_per_run: int = 12
    post_remind_cooldown_turns: int = 2
    enable_reply_intent_online: bool = True
    # Stage 2.5 (C6c) declarative variant metadata.  Defaults are inert so the
    # legacy Stage 2 arms and their canonical digest stay byte-identical.
    stage25_variant: str | None = None
    detect_only: bool = False
    stage25_balance_enabled: bool = True
    # Stage 2.5 W1-5 baseline strategy modes.  The default keeps the existing
    # differentiated action table and is omitted from the canonical payload so
    # legacy digests stay byte-identical.
    strategy_mode: StrategyMode = "differentiated"
    # ISSUE-04 A/B prompt style switch and the independent governance template
    # identity; both are part of the canonical policy payload.
    prompt_style: PromptStyle = "direct_action"
    governance_template_version: str = GOVERNANCE_TEMPLATE_VERSION
    governance_template_digest: str = field(
        default_factory=governance_template_set_digest
    )
    # TokenGuard-v3 controls.  Every default is inert and omitted from the
    # canonical payload so legacy digests stay byte-identical.
    f4_guidance_mode: F4GuidanceMode = "legacy"
    f4_repeat_threshold: int = 1
    f4_session_cap: int = 0
    balance_soft_reminder_session_cap: int = 0
    balance_ineffective_pause_threshold: int = 0
    balance_dedup_per_subtype_op: bool = False
    balance_receipt_count_mode: BalanceReceiptCountMode = "legacy_all"
    enforce_workspace_isolation_when_detect_only: bool = False
    v3_remove_narrow_reads_wording: bool = False
    # B2/B3 independent policy toggles.  Every default is inert and omitted
    # from the canonical payload so legacy and B1 digests stay byte-identical.
    enable_post_execute_folding: bool = False
    post_execute_fold_threshold_chars: int = 20000
    enable_exact_repeat_pointer_replacement: bool = False
    enable_f2_chunk_merge_guide: bool = False
    f2_chunk_merge_max_remaining_lines: int = 600
    enable_stagnation_breaker: bool = False
    stagnation_repeat_threshold: int = 3
    enable_full_write_patch_guide: bool = False
    terse_prompt_baseline: bool = False
    # Stage 2 mature governance controls (inert defaults keep all legacy/v3 digests identical).
    separate_authorized_and_evidence_scope: bool = False
    enable_exploration_drift_semantic: bool = False
    exploration_drift_streak_threshold: int = 8
    exploration_drift_turn_threshold: int = 5
    exploration_drift_max_calls: int = 2
    exploration_drift_cooldown_calls: int = 6
    # Stage 2 V2 staged behavioral governance & selective append-time narrowing controls.
    enable_staged_behavior_governance: bool = False
    staged_max_semantic_calls: int = 3
    staged_max_visible_reminders: int = 2
    f4_narrow_stage2_filter: bool = False
    enable_selective_append_narrowing: bool = False
    # Stage 2 V2.2 staged breakthrough controls (inert defaults keep legacy digests identical).
    staged_v22_mode: bool = False
    staged_enable_w1: bool = True
    staged_enable_w2: bool = True
    staged_enable_w3: bool = True
    staged_enable_semantic: bool = True
    staged_drop_low_leverage: bool = False
    staged_placebo_mode: bool = False
    # Stage 2 V2.3: comma-separated deterministic levers (see staged_levers.py).
    staged_levers: str = ""
    # V26: notes and blocks state only what recorded output or the user's own
    # words show (see verified_finish.py and write_targets.py).
    verified_feedback: bool = False
    # V27: wider reading of user bans (user_bans.py) and shorter, better aimed
    # progress notes (staged_levers.py).  Needs ``verified_feedback``.
    focused_feedback: bool = False
    # V28: constraint-first reminder quality gate (reminder_balance.py).  Needs
    # ``focused_feedback``.
    balance_quality_gate: bool = False
    # V29: checklist-guided levers (staged_levers.py).  Needs
    # ``balance_quality_gate``.
    checklist_guided: bool = False
    # V30: qualified first-retry release for verified E.2 user constraints
    # (never workspace isolation) and ultra-short subtype-specific BLOCK_PRE
    # wording.  Defaults stay False so V26-V29 digests are byte-identical.
    allow_e2_retry_release: bool = False
    v30_specific_block_wording: bool = False

    def __post_init__(self) -> None:
        # Copy first: a caller-supplied dict must not stay mutable behind us.
        object.__setattr__(
            self, "subtype_actions", MappingProxyType(dict(self.subtype_actions))
        )
        if not isinstance(self.ablation_arm, AblationArm):
            raise ValueError("invalid_arm")
        if not isinstance(self.retry_release_rule, RetryReleaseRule):
            raise ValueError(
                f"invalid_retry_release_rule: {self.retry_release_rule!r}"
            )
        if (
            isinstance(self.balance_persistence_limit, bool)
            or not isinstance(self.balance_persistence_limit, int)
            or self.balance_persistence_limit < 2
        ):
            raise ValueError(
                f"invalid_balance_persistence_limit: {self.balance_persistence_limit!r}"
            )
        if not isinstance(self.enable_f6_online_llm, bool):
            raise ValueError("invalid_enable_f6_online_llm")
        if not isinstance(self.enable_reply_intent_online, bool):
            raise ValueError("invalid_enable_reply_intent_online")
        if not isinstance(self.semantic_block_requires_structural_match, bool):
            raise ValueError("invalid_semantic_block_requires_structural_match")
        if (
            not isinstance(self.pre_intent_gate_mode, str)
            or self.pre_intent_gate_mode not in _PRE_INTENT_GATE_MODES
        ):
            raise ValueError(
                f"invalid_pre_intent_gate_mode: {self.pre_intent_gate_mode!r}"
            )
        if (
            isinstance(self.max_intent_llm_calls_per_run, bool)
            or not isinstance(self.max_intent_llm_calls_per_run, int)
            or self.max_intent_llm_calls_per_run < 0
        ):
            raise ValueError(
                "invalid_max_intent_llm_calls_per_run: "
                f"{self.max_intent_llm_calls_per_run!r}"
            )
        if (
            isinstance(self.post_remind_cooldown_turns, bool)
            or not isinstance(self.post_remind_cooldown_turns, int)
            or self.post_remind_cooldown_turns < 0
        ):
            raise ValueError(
                "invalid_post_remind_cooldown_turns: "
                f"{self.post_remind_cooldown_turns!r}"
            )
        if self.stage25_variant is not None and (
            not isinstance(self.stage25_variant, str)
            or not self.stage25_variant.strip()
        ):
            raise ValueError(
                f"invalid_stage25_variant: {self.stage25_variant!r}"
            )
        if not isinstance(self.detect_only, bool):
            raise ValueError("invalid_detect_only")
        if not isinstance(self.stage25_balance_enabled, bool):
            raise ValueError("invalid_stage25_balance_enabled")
        if (
            not isinstance(self.strategy_mode, str)
            or self.strategy_mode not in _STRATEGY_MODES
        ):
            raise ValueError(
                f"invalid_strategy_mode: {self.strategy_mode!r}"
            )
        if (
            not isinstance(self.prompt_style, str)
            or self.prompt_style not in _PROMPT_STYLES
        ):
            raise ValueError(f"invalid_prompt_style: {self.prompt_style!r}")
        if (
            not isinstance(self.governance_template_version, str)
            or not self.governance_template_version.strip()
        ):
            raise ValueError(
                "invalid_governance_template_version: "
                f"{self.governance_template_version!r}"
            )
        if (
            not isinstance(self.governance_template_digest, str)
            or not self.governance_template_digest.strip()
        ):
            raise ValueError(
                "invalid_governance_template_digest: "
                f"{self.governance_template_digest!r}"
            )
        if (
            not isinstance(self.f4_guidance_mode, str)
            or self.f4_guidance_mode not in _F4_GUIDANCE_MODES
        ):
            raise ValueError(
                f"invalid_f4_guidance_mode: {self.f4_guidance_mode!r}"
            )
        if (
            isinstance(self.f4_repeat_threshold, bool)
            or not isinstance(self.f4_repeat_threshold, int)
            or self.f4_repeat_threshold < 1
        ):
            raise ValueError(
                "invalid_f4_repeat_threshold: "
                f"{self.f4_repeat_threshold!r}"
            )
        if (
            isinstance(self.f4_session_cap, bool)
            or not isinstance(self.f4_session_cap, int)
            or self.f4_session_cap < 0
        ):
            raise ValueError(
                f"invalid_f4_session_cap: {self.f4_session_cap!r}"
            )
        if (
            isinstance(self.balance_soft_reminder_session_cap, bool)
            or not isinstance(self.balance_soft_reminder_session_cap, int)
            or self.balance_soft_reminder_session_cap < 0
        ):
            raise ValueError(
                "invalid_balance_soft_reminder_session_cap: "
                f"{self.balance_soft_reminder_session_cap!r}"
            )
        if (
            isinstance(self.balance_ineffective_pause_threshold, bool)
            or not isinstance(self.balance_ineffective_pause_threshold, int)
            or self.balance_ineffective_pause_threshold < 0
        ):
            raise ValueError(
                "invalid_balance_ineffective_pause_threshold: "
                f"{self.balance_ineffective_pause_threshold!r}"
            )
        if not isinstance(self.balance_dedup_per_subtype_op, bool):
            raise ValueError("invalid_balance_dedup_per_subtype_op")
        if (
            not isinstance(self.balance_receipt_count_mode, str)
            or self.balance_receipt_count_mode not in _BALANCE_RECEIPT_COUNT_MODES
        ):
            raise ValueError(
                "invalid_balance_receipt_count_mode: "
                f"{self.balance_receipt_count_mode!r}"
            )
        if not isinstance(self.enforce_workspace_isolation_when_detect_only, bool):
            raise ValueError(
                "invalid_enforce_workspace_isolation_when_detect_only"
            )
        if not isinstance(self.v3_remove_narrow_reads_wording, bool):
            raise ValueError("invalid_v3_remove_narrow_reads_wording")
        if not isinstance(self.enable_post_execute_folding, bool):
            raise ValueError("invalid_enable_post_execute_folding")
        if (
            isinstance(self.post_execute_fold_threshold_chars, bool)
            or not isinstance(self.post_execute_fold_threshold_chars, int)
            or self.post_execute_fold_threshold_chars < 1000
        ):
            raise ValueError(
                "invalid_post_execute_fold_threshold_chars: "
                f"{self.post_execute_fold_threshold_chars!r}"
            )
        if not isinstance(self.enable_exact_repeat_pointer_replacement, bool):
            raise ValueError(
                "invalid_enable_exact_repeat_pointer_replacement"
            )
        if not isinstance(self.enable_f2_chunk_merge_guide, bool):
            raise ValueError("invalid_enable_f2_chunk_merge_guide")
        if (
            isinstance(self.f2_chunk_merge_max_remaining_lines, bool)
            or not isinstance(self.f2_chunk_merge_max_remaining_lines, int)
            or self.f2_chunk_merge_max_remaining_lines < 1
        ):
            raise ValueError(
                "invalid_f2_chunk_merge_max_remaining_lines: "
                f"{self.f2_chunk_merge_max_remaining_lines!r}"
            )
        if not isinstance(self.enable_stagnation_breaker, bool):
            raise ValueError("invalid_enable_stagnation_breaker")
        if (
            isinstance(self.stagnation_repeat_threshold, bool)
            or not isinstance(self.stagnation_repeat_threshold, int)
            or self.stagnation_repeat_threshold < 2
        ):
            raise ValueError(
                "invalid_stagnation_repeat_threshold: "
                f"{self.stagnation_repeat_threshold!r}"
            )
        if not isinstance(self.enable_full_write_patch_guide, bool):
            raise ValueError("invalid_enable_full_write_patch_guide")
        if not isinstance(self.terse_prompt_baseline, bool):
            raise ValueError("invalid_terse_prompt_baseline")
        if not isinstance(self.separate_authorized_and_evidence_scope, bool):
            raise ValueError("invalid_separate_authorized_and_evidence_scope")
        if not isinstance(self.enable_exploration_drift_semantic, bool):
            raise ValueError("invalid_enable_exploration_drift_semantic")
        if (
            isinstance(self.exploration_drift_streak_threshold, bool)
            or not isinstance(self.exploration_drift_streak_threshold, int)
            or self.exploration_drift_streak_threshold < 2
        ):
            raise ValueError(
                "invalid_exploration_drift_streak_threshold: "
                f"{self.exploration_drift_streak_threshold!r}"
            )
        if (
            isinstance(self.exploration_drift_turn_threshold, bool)
            or not isinstance(self.exploration_drift_turn_threshold, int)
            or self.exploration_drift_turn_threshold < 1
        ):
            raise ValueError(
                "invalid_exploration_drift_turn_threshold: "
                f"{self.exploration_drift_turn_threshold!r}"
            )
        if (
            isinstance(self.exploration_drift_max_calls, bool)
            or not isinstance(self.exploration_drift_max_calls, int)
            or self.exploration_drift_max_calls < 0
        ):
            raise ValueError(
                "invalid_exploration_drift_max_calls: "
                f"{self.exploration_drift_max_calls!r}"
            )
        if (
            isinstance(self.exploration_drift_cooldown_calls, bool)
            or not isinstance(self.exploration_drift_cooldown_calls, int)
            or self.exploration_drift_cooldown_calls < 1
        ):
            raise ValueError(
                "invalid_exploration_drift_cooldown_calls: "
                f"{self.exploration_drift_cooldown_calls!r}"
            )
        if not isinstance(self.enable_staged_behavior_governance, bool):
            raise ValueError("invalid_enable_staged_behavior_governance")
        if (
            isinstance(self.staged_max_semantic_calls, bool)
            or not isinstance(self.staged_max_semantic_calls, int)
            or self.staged_max_semantic_calls < 0
        ):
            raise ValueError(
                "invalid_staged_max_semantic_calls: "
                f"{self.staged_max_semantic_calls!r}"
            )
        if (
            isinstance(self.staged_max_visible_reminders, bool)
            or not isinstance(self.staged_max_visible_reminders, int)
            or self.staged_max_visible_reminders < 0
        ):
            raise ValueError(
                "invalid_staged_max_visible_reminders: "
                f"{self.staged_max_visible_reminders!r}"
            )
        if not isinstance(self.f4_narrow_stage2_filter, bool):
            raise ValueError("invalid_f4_narrow_stage2_filter")
        if not isinstance(self.enable_selective_append_narrowing, bool):
            raise ValueError("invalid_enable_selective_append_narrowing")
        for field_name in (
            "staged_v22_mode",
            "staged_enable_w1",
            "staged_enable_w2",
            "staged_enable_w3",
            "staged_enable_semantic",
            "staged_drop_low_leverage",
            "staged_placebo_mode",
            "verified_feedback",
            "focused_feedback",
            "balance_quality_gate",
            "checklist_guided",
            "allow_e2_retry_release",
            "v30_specific_block_wording",
        ):
            if not isinstance(getattr(self, field_name), bool):
                raise ValueError(f"invalid_{field_name}")
        if self.focused_feedback and not self.verified_feedback:
            raise ValueError("focused_feedback_needs_verified_feedback")
        if self.balance_quality_gate and not self.focused_feedback:
            raise ValueError("balance_quality_gate_needs_focused_feedback")
        if self.checklist_guided and not self.balance_quality_gate:
            raise ValueError("checklist_guided_needs_balance_quality_gate")
        if not isinstance(self.staged_levers, str):
            raise ValueError("invalid_staged_levers")
        for subtype, action in self.subtype_actions.items():
            if subtype not in ACTIVE_SUBTYPES:
                raise ValueError(f"inactive_subtype: {subtype!r}")
            if not isinstance(action, InterventionAction):
                raise ValueError(
                    f"invalid_action for {subtype!r}: {action!r}"
                )
        if not isinstance(self.no_block_fallback, InterventionAction):
            raise ValueError(
                f"invalid_no_block_fallback: {self.no_block_fallback!r}"
            )
        if self.no_block_fallback not in _NO_BLOCK_FALLBACKS:
            raise ValueError(
                "invalid_no_block_fallback: "
                f"{self.no_block_fallback.value}"
            )

    def canonical_policy_payload(self) -> dict[str, Any]:
        """Return a deterministic JSON-serializable policy snapshot."""
        payload: dict[str, Any] = {
            "policy_revision": self.policy_revision,
            "ablation_arm": self.ablation_arm.value,
            "subtype_actions": {
                subtype: self.subtype_actions.get(
                    subtype, InterventionAction.OBSERVE_ONLY
                ).value
                for subtype in sorted(ACTIVE_SUBTYPES)
            },
            "intent_model": self.intent_model,
            "f6_semantic_model": self.f6_semantic_model,
            "enable_f5_online": bool(self.enable_f5_online),
            "enable_f6_online": bool(self.enable_f6_online),
            "enable_f6_online_llm": bool(self.enable_f6_online_llm),
            "no_block_fallback": self.no_block_fallback.value,
            "retry_release_rule": self.retry_release_rule.value,
            "balance_persistence_limit": self.balance_persistence_limit,
            "semantic_block_requires_structural_match": bool(
                self.semantic_block_requires_structural_match
            ),
            "pre_intent_gate_mode": self.pre_intent_gate_mode,
            "max_intent_llm_calls_per_run": self.max_intent_llm_calls_per_run,
            "post_remind_cooldown_turns": self.post_remind_cooldown_turns,
            "prompt_style": self.prompt_style,
            "governance_template_version": self.governance_template_version,
            "governance_template_digest": self.governance_template_digest,
        }
        # Backward-compatible default True is omitted so existing canonical
        # digests stay byte-identical; only an explicit opt-out is recorded.
        if not self.enable_reply_intent_online:
            payload["enable_reply_intent_online"] = False
        if (
            self.stage25_variant is not None
            or self.detect_only
            or not self.stage25_balance_enabled
        ):
            payload["stage25"] = {
                "variant": self.stage25_variant,
                "detect_only": bool(self.detect_only),
                "balance_enabled": bool(self.stage25_balance_enabled),
            }
        if self.strategy_mode != "differentiated":
            payload["strategy_mode"] = self.strategy_mode
        v3_defaults: dict[str, Any] = {
            "f4_guidance_mode": "legacy",
            "f4_repeat_threshold": 1,
            "f4_session_cap": 0,
            "balance_soft_reminder_session_cap": 0,
            "balance_ineffective_pause_threshold": 0,
            "balance_dedup_per_subtype_op": False,
            "balance_receipt_count_mode": "legacy_all",
            "enforce_workspace_isolation_when_detect_only": False,
            "v3_remove_narrow_reads_wording": False,
            "enable_post_execute_folding": False,
            "post_execute_fold_threshold_chars": 20000,
            "enable_exact_repeat_pointer_replacement": False,
            "enable_f2_chunk_merge_guide": False,
            "f2_chunk_merge_max_remaining_lines": 600,
            "enable_stagnation_breaker": False,
            "stagnation_repeat_threshold": 3,
            "enable_full_write_patch_guide": False,
            "terse_prompt_baseline": False,
            "separate_authorized_and_evidence_scope": False,
            "enable_exploration_drift_semantic": False,
            "exploration_drift_streak_threshold": 8,
            "exploration_drift_turn_threshold": 5,
            "exploration_drift_max_calls": 2,
            "exploration_drift_cooldown_calls": 6,
            "enable_staged_behavior_governance": False,
            "staged_max_semantic_calls": 3,
            "staged_max_visible_reminders": 2,
            "f4_narrow_stage2_filter": False,
            "enable_selective_append_narrowing": False,
            "staged_v22_mode": False,
            "staged_enable_w1": True,
            "staged_enable_w2": True,
            "staged_enable_w3": True,
            "staged_enable_semantic": True,
            "staged_drop_low_leverage": False,
            "staged_placebo_mode": False,
            "staged_levers": "",
            "verified_feedback": False,
            "focused_feedback": False,
            "balance_quality_gate": False,
            "checklist_guided": False,
            "allow_e2_retry_release": False,
            "v30_specific_block_wording": False,
        }
        v3_controls = {
            name: getattr(self, name)
            for name, default in v3_defaults.items()
            if getattr(self, name) != default
        }
        if v3_controls:
            payload["v3_controls"] = v3_controls
        return payload

    # -- pre-execution detector switches ----------------------------------
    # Asked before the detector is invoked, so a skipped detector costs zero
    # work and zero LLM requests.

    def should_run_any_detection(self) -> bool:
        return self.ablation_arm not in _PASSIVE_ARMS

    def should_run_intent_detector(self) -> bool:
        return (
            self.ablation_arm not in _PASSIVE_ARMS
            and self.ablation_arm is not AblationArm.NO_INTENT
        )

    def should_run_ineff_detectors(self) -> bool:
        return (
            self.ablation_arm not in _PASSIVE_ARMS
            and self.ablation_arm is not AblationArm.NO_INEFF
        )

    def should_run_f6_verifier(self) -> bool:
        return self.should_run_ineff_detectors() and self.enable_f6_online

    def should_run_f6_llm_verifier(self) -> bool:
        return (
            self.should_run_ineff_detectors()
            and self.enable_f6_online
            and self.enable_f6_online_llm
        )

    def is_balance_enabled(self) -> bool:
        return (
            self.ablation_arm not in _PASSIVE_ARMS
            and self.ablation_arm is not AblationArm.NO_BALANCE
            and bool(self.stage25_balance_enabled)
        )

    # -- action resolution ------------------------------------------------

    def resolve_action(
        self,
        hit: NormalizedSubtype,
        *,
        stage: Stage4,
        host_capabilities: frozenset[str] | None = None,
    ) -> InterventionAction:
        """Resolve the action for *hit*, honouring arm and host constraints.

        Stage and hit shape are verified first, then the arm bans, then the
        configured action, the host carrier and, last of all, the final veto in
        :meth:`constrain_final`.
        """

        if stage not in _STAGES:
            raise ValueError("invalid_stage")
        subtype = hit.policy_subtype
        if subtype not in ACTIVE_SUBTYPES or hit.raw_subtype != subtype:
            return InterventionAction.OBSERVE_ONLY
        if self.detect_only:
            # V0-D keeps every detector enabled but suppress every action and
            # every fallback route without reusing a passive arm.
            return InterventionAction.OBSERVE_ONLY
        if self.ablation_arm in _PASSIVE_ARMS:
            return InterventionAction.OBSERVE_ONLY
        if self.ablation_arm is AblationArm.NO_INTENT and subtype.startswith("E."):
            return InterventionAction.OBSERVE_ONLY
        if self.ablation_arm is AblationArm.NO_INEFF and subtype.startswith("F."):
            return InterventionAction.OBSERVE_ONLY

        action = self.subtype_actions.get(
            subtype, InterventionAction.OBSERVE_ONLY
        )
        if action is not InterventionAction.OBSERVE_ONLY:
            if self.strategy_mode == "uniform_remind":
                action = InterventionAction.REMIND_POST
            elif self.strategy_mode == "uniform_block":
                action = (
                    InterventionAction.BLOCK_PRE
                    if stage == "pre"
                    else InterventionAction.REMIND_POST
                )
            elif self.strategy_mode == "uniform_escalate":
                # The governor escalates a repeated (subtype, target) in a
                # later model decision to BLOCK_PRE at the pre stage.
                action = InterventionAction.REMIND_POST
        if self.ablation_arm is AblationArm.NO_BLOCK and action in _BLOCKING_ACTIONS:
            # ``no_block_fallback`` is validated at construction, so this
            # downgrade can never reintroduce a denial or a cancel.
            action = self.no_block_fallback
        action = self._apply_host_constraints(
            action, stage=stage, host_capabilities=host_capabilities
        )
        if (
            self.verified_feedback
            and subtype == "E.2"
            and action in _REMINDING_ACTIONS
        ):
            # A reminder has no proof that the user's words cover the action.
            return InterventionAction.OBSERVE_ONLY
        return self.constrain_final(
            action, host_capabilities=host_capabilities
        )

    @staticmethod
    def _prompt_available(host_capabilities: frozenset[str] | None) -> bool:
        return host_capabilities is None or "prompt_context" in host_capabilities

    def _apply_host_constraints(
        self,
        action: InterventionAction,
        *,
        stage: Stage4,
        host_capabilities: frozenset[str] | None,
    ) -> InterventionAction:
        def soften() -> InterventionAction:
            if self._prompt_available(host_capabilities):
                return InterventionAction.REMIND_POST
            return InterventionAction.OBSERVE_ONLY

        if action is InterventionAction.BLOCK_PRE:
            can_deny = host_capabilities is None or "pre_tool_deny" in host_capabilities
            return action if stage == "pre" and can_deny else soften()
        if action is InterventionAction.CANCEL_IN_FLIGHT:
            can_cancel = (
                host_capabilities is not None and "in_flight_cancel" in host_capabilities
            )
            return action if can_cancel else soften()
        return action

    def constrain_final(
        self,
        action: InterventionAction,
        *,
        host_capabilities: frozenset[str] | None,
    ) -> InterventionAction:
        """The last veto before any payload is built.

        Each rule is checked on its own and erases the intervention to
        ``OBSERVE_ONLY`` when violated: a VANILLA run acts never, NO_REMIND
        bans both proactive prompts, NO_BLOCK bans denial and cancellation,
        and a host without ``prompt_context`` has no carrier for a prompt.
        """

        if self.detect_only or self.ablation_arm in _PASSIVE_ARMS:
            return InterventionAction.OBSERVE_ONLY
        if (
            self.ablation_arm is AblationArm.NO_REMIND
            and action in _REMINDING_ACTIONS
        ):
            return InterventionAction.OBSERVE_ONLY
        if (
            self.ablation_arm is AblationArm.NO_BLOCK
            and action in _BLOCKING_ACTIONS
        ):
            return InterventionAction.OBSERVE_ONLY
        if action in _REMINDING_ACTIONS and not self._prompt_available(
            host_capabilities
        ):
            return InterventionAction.OBSERVE_ONLY
        return action


@dataclass(frozen=True)
class OnlineDeliveryPayload:
    """An online intervention, independent of the legacy product target."""

    delivery_id: str
    session_id: str
    call_id: str | None
    policy_subtype: str
    raw_subtype: str
    major_class: BehaviorMajorClass
    action: InterventionAction
    message: str
    policy_revision: str
    stage: str
    evidence_summary: str = ""
    template_version: str = GOVERNANCE_TEMPLATE_VERSION
    template_set_digest: str = ""
    render_digest: str = ""

    def __post_init__(self) -> None:
        if not self.template_set_digest:
            object.__setattr__(
                self, "template_set_digest", governance_template_set_digest()
            )
        expected_render_digest = render_digest(self.message)
        if self.render_digest != expected_render_digest:
            object.__setattr__(self, "render_digest", expected_render_digest)


@dataclass(frozen=True)
class RenderResult:
    """One rendered message plus its governance template metadata."""

    message: str
    template_version: str
    template_set_digest: str
    render_digest: str


#: A trusted-index reference is short and ASCII-only.  Anything else --
#: diagnostics, paths, cross-actor ids -- is not a reference and is omitted.
_SAFE_REFERENCE = re.compile(r"[A-Za-z0-9._-]{1,32}")

_SECOND_DENIAL_CORRECTION = "already blocked once"

#: One fixed natural-language action phrase per active policy subtype (C48-safe; no code leaks).
_SUBTYPE_DESCRIPTIONS: Mapping[str, str] = MappingProxyType({
    "A.1": "reading the same unchanged file again",
    "B.1": "repeating the same file modification without new state",
    "C.1": "re-running the same check with unchanged inputs and files",
    "C.2": "continuing after the current step is already known to be infeasible",
    "D.1": "producing a result that recent turns never use",
    "E.1": "performing unrequested changes outside the requested task scope",
    "E.2": "violating an explicit constraint in the user's request",
    "E.3": "modifying state when the user only asked a question",
    "F.1": "reading or searching far beyond the already-known location",
    "F.2": "splitting one same-target change into several calls without new information",
    "F.3": "dispatching a subagent for a small step that is cheaper to do directly",
    "F.4": "taking a slow or indirect step when a more direct check is available",
    "F.6": "reporting completion without running verification",
})

#: One fixed actionable alternative per guided low-efficiency subtype.  The
#: values are C48-safe: no source keys, no paper ids, no internal codes.
_GUIDE_ACTIONS: Mapping[str, str] = MappingProxyType({
    "F.1": "narrow this read/search to the already-known location",
    "F.2": "merge the split reads or edits into one consolidated call",
    "F.3": "perform this small step directly instead of dispatching a subagent",
    "F.4": (
        "keep this result (do not re-run it); for future lookups, prefer "
        "the direct native tool instead of shell"
    ),
    "F.6": (
        "if permitted, run the build or tests to verify before reporting "
        "completion; otherwise state that it was not verified"
    ),
})
_GUIDE_FALLBACK = "take the most direct next step"

#: Blocked-pre short fallback subjects per active subtype.  The primary
#: denial wording is built from ``_SUBTYPE_DESCRIPTIONS``; these guaranteed
#: short phrases are used only when hint/ref/style would exceed 160 chars.
_BLOCKED_PRE_TEMPLATES: Mapping[str, str] = MappingProxyType({
    "A.1": "repeated read of an unchanged file",
    "B.1": "unchanged write with no new effect",
    "C.1": "unchanged retry of the same check",
    "C.2": "step already proven infeasible",
    "D.1": "result recent turns never use",
    "E.1": "change outside requested scope",
    "E.2": "action violates a user constraint",
    "E.3": "state change for a question only",
    "F.1": "lookup beyond the known location",
    "F.2": "split same-target change across calls",
    "F.3": "subagent for a small direct step",
    "F.4": "slow or indirect shell step",
    "F.6": "completion without verification",
})

#: 5-state direct templates (no questioning, no internal codes).
_PRE_ADVISORY_TEMPLATES: Mapping[str, str] = MappingProxyType({
    "A.1": "Keep this call within the requested scope; do not repeat the read.",
    "B.1": "Keep this call within the requested scope; skip this unchanged write.",
    "C.1": "Skip this unchanged retry and change inputs or stop.",
    "C.2": "Stop this infeasible step instead of continuing.",
    "D.1": "Keep this call within the requested scope; ensure this result is used.",
    "E.1": "Keep this call within the requested scope.",
    "E.2": "Respect the user's explicit constraint before acting.",
    "E.3": "Do not modify state; the user only asked a question.",
    "F.1": "Narrow this read or search to the already-known location.",
    "F.2": "Combine remaining edits into one call.",
    "F.3": "Do this small step directly instead of dispatching a subagent.",
    "F.4": "Use the direct native tool instead of shell.",
    "F.6": "Run verification before reporting completion.",
})

_POST_COMPLETE_TEMPLATES: Mapping[str, str] = MappingProxyType({
    "A.1": "Keep this result; do not repeat this read.",
    "B.1": "Keep this result; do not repeat this unchanged write.",
    "C.1": "Keep this result; do not re-run this unchanged check.",
    "C.2": "Stop here; do not continue this infeasible step.",
    "D.1": "Keep this result; use it next; do not repeat the call.",
    "E.1": "Keep this result and stay within the requested task scope.",
    "E.2": "Keep this result; respect the user's explicit constraint.",
    "E.3": "Keep this result; do not modify state for a question.",
    "F.1": "Keep this result; narrow future reads to the known location.",
    "F.2": "Keep this result; combine remaining edits into one call.",
    "F.3": "Keep this result; do future small steps directly.",
    "F.4": (
        "Reuse this output (do not re-run); for future lookups, use the "
        "direct native tool instead of shell."
    ),
    "F.6": "Keep this result; verify if permitted, else state it was not verified.",
})

_POST_FAILED_OR_TRUNCATED_TEMPLATES: Mapping[str, str] = MappingProxyType({
    "A.1": "Previous call failed or was truncated; narrow the next read or stop.",
    "B.1": "Previous write failed or was truncated; adjust the change or stop.",
    "C.1": "Previous check failed or was truncated; adjust inputs or stop.",
    "C.2": "Previous step failed or was truncated; stop or change approach.",
    "D.1": "Previous call failed or was truncated; redo only what is needed.",
    "E.1": "Previous call failed or was truncated; keep remaining work in scope.",
    "E.2": "Previous call failed or was truncated; respect the user constraint.",
    "E.3": "Previous call failed or was truncated; do not modify state.",
    "F.1": "Previous read was truncated; narrow the next read.",
    "F.2": "Previous edit failed or was truncated; adjust it or stop.",
    "F.3": "Previous subagent step failed or was truncated; do it directly.",
    "F.4": "Previous shell step failed or was truncated; adjust it or stop.",
    "F.6": "Verification failed or was truncated; rerun it or say it was not verified.",
})

_REPLY_OR_STOP_TEMPLATES: Mapping[str, str] = MappingProxyType({
    "A.1": "Do not repeat this read; finish with the result you have.",
    "B.1": "Do not repeat this unchanged write; finish with the current state.",
    "C.1": "Do not re-run this unchanged check; adjust inputs or stop.",
    "C.2": "Stop continuing this infeasible step and finish.",
    "D.1": "Use the result you have before finishing.",
    "E.1": "Keep the final work within the requested task scope.",
    "E.2": "Resolve the violated user constraint before finishing.",
    "E.3": "Do not modify state in reply; answer the user's question.",
    "F.1": "Narrow any final read or search to the known location.",
    "F.2": "Combine any remaining edits into one call before finishing.",
    "F.3": "Do any remaining small step directly without a subagent.",
    "F.4": "Use the direct native tool instead of shell before finishing.",
    "F.6": "Run verification if permitted, or state clearly that it was not verified.",
})

#: Optional concrete-hint templates per state.  Subtypes without an override
#: use a clean parenthetical insertion before the final period.
_STATE_HINT_TEMPLATES: Mapping[str, Mapping[str, str]] = MappingProxyType({
    "pre_advisory": MappingProxyType({
        "E.1": "Keep this call within the requested scope ({hint}).",
        "E.2": "Respect the user's explicit constraint ({hint}) before acting.",
        "E.3": "Do not modify state ({hint}); the user only asked a question.",
        "F.1": "Narrow this read or search to {hint}.",
        "F.4": "Use {hint} instead of shell.",
    }),
    "post_complete": MappingProxyType({
        "E.1": "Keep this result; stay within the requested task scope ({hint}).",
        "E.2": "Keep this result; respect the user's explicit constraint ({hint}).",
        "E.3": "Keep this result and do not modify state ({hint}).",
        "F.1": "Keep this result; narrow the next read to {hint}.",
        "F.2": "Keep this result; combine remaining edits into {hint}.",
        "F.4": (
            "Reuse this output (do not re-run); next time use {hint} "
            "instead of shell."
        ),
    }),
    "post_failed_or_truncated": MappingProxyType({
        "E.2": "Respect the user constraint ({hint}); previous call failed or was truncated.",
        "F.1": "Previous output was truncated; narrow the next read to {hint}.",
        "F.4": "Previous shell step failed or was truncated; use {hint} next time.",
    }),
    "reply_or_stop": MappingProxyType({
        "E.2": "Resolve the violated user constraint ({hint}) before finishing.",
        "F.1": "Narrow any final read or search to {hint}.",
        "F.4": "Use {hint} instead of shell before finishing.",
        "F.6": "Verify with {hint} if permitted, or state it was not verified.",
    }),
})

#: A/B prompt-style tails.  ``direct_action`` adds nothing; the anti-recheck
#: variant appends one short declarative tail without ever slicing a message.
_PROMPT_STYLE_TAILS: Mapping[str, Mapping[str, str]] = MappingProxyType({
    "pre": MappingProxyType({
        "direct_action": "",
        "explicit_no_recheck": "Proceed directly without re-checking.",
    }),
    "post": MappingProxyType({
        "direct_action": "",
        "explicit_no_recheck": "Move on without re-checking.",
    }),
})

#: Questioning / self-doubt templates are banned even inside concrete hints.
_QUESTIONING_PHRASES: tuple[str, ...] = (
    "check whether",
    "consider if",
    "verify whether",
    "are you sure",
)


def trusted_reference(ref: str | None) -> str | None:
    """Return *ref* only when it has the trusted short form; else ``None``."""

    if not isinstance(ref, str):
        return None
    return ref if _SAFE_REFERENCE.fullmatch(ref) is not None else None


_trusted_reference = trusted_reference


def _validate_render_inputs(
    hit: NormalizedSubtype, action: InterventionAction, repair: bool
) -> None:
    """Reject anything that is not an already-bound policy value."""

    if not isinstance(hit, NormalizedSubtype):
        raise ValueError("invalid_hit")
    if not isinstance(action, InterventionAction):
        raise ValueError("invalid_action")
    if not isinstance(repair, bool):
        raise ValueError("invalid_repair")
    if (
        hit.policy_subtype not in ACTIVE_SUBTYPES
        or hit.raw_subtype != hit.policy_subtype
    ):
        raise ValueError("inactive_subtype")
    expected_major = _TIER_TO_MAJOR.get(
        SUBTYPE_TO_TIER.get(hit.policy_subtype)
    )
    if expected_major is None or expected_major is not hit.major_class:
        raise ValueError("unbound_major_class")


def _has_questioning_phrase(text: str) -> bool:
    folded = text.casefold()
    return "?" in text or any(
        phrase in folded for phrase in _QUESTIONING_PHRASES
    )


def _sanitize_concrete_hint(hint: str | None) -> str | None:
    """Return one short printable hint without code leaks or questions."""

    if not isinstance(hint, str) or not hint.strip():
        return None
    cleaned = "".join(ch if ch.isprintable() else " " for ch in hint)
    cleaned = " ".join(cleaned.split())
    if not cleaned:
        return None
    if _INTERNAL_CODE_RE.search(cleaned) is not None:
        return None
    if _has_questioning_phrase(cleaned):
        return None
    if len(cleaned) > _MAX_CONCRETE_HINT_CHARS:
        clipped = cleaned[:_MAX_CONCRETE_HINT_CHARS]
        if " " in clipped:
            clipped = clipped.rsplit(" ", 1)[0]
        cleaned = clipped.rstrip(" .,;:-")
    if not cleaned or _INTERNAL_CODE_RE.search(cleaned) is not None:
        return None
    if _has_questioning_phrase(cleaned):
        return None
    return cleaned


def _state_plain_templates(state: ExecutionState) -> Mapping[str, str]:
    return {
        ExecutionState.PRE_ADVISORY: _PRE_ADVISORY_TEMPLATES,
        ExecutionState.POST_COMPLETE: _POST_COMPLETE_TEMPLATES,
        ExecutionState.POST_FAILED_OR_TRUNCATED: (
            _POST_FAILED_OR_TRUNCATED_TEMPLATES
        ),
        ExecutionState.REPLY_OR_STOP: _REPLY_OR_STOP_TEMPLATES,
    }[state]


#: Concise fallback bodies that always fit with a maximum hint, reference and
#: style tail; used only when a primary template would exceed 160 chars.
_SHORT_FALLBACK_TEMPLATES: Mapping[str, Mapping[str, str]] = MappingProxyType({
    "post_complete": MappingProxyType({
        "F.4": "Keep this result; do not re-run; use the direct tool next time.",
    }),
})

#: TokenGuard-v3 conflict-free wording overlays (opt-in via ``v3_wording``).
#: Only the overridden subtypes/states change; legacy defaults stay untouched.
_V3_PLAIN_TEMPLATES: Mapping[str, Mapping[str, str]] = MappingProxyType({
    "pre_advisory": MappingProxyType({
        "F.4": "Use a narrower direct lookup.",
    }),
    "post_complete": MappingProxyType({
        "F.1": "Keep this result; avoid redundant broad scans.",
        "F.4": (
            "Reuse this output (do not re-run); next time use a narrower "
            "direct lookup."
        ),
    }),
    "reply_or_stop": MappingProxyType({
        "F.4": "Use a narrower direct lookup.",
    }),
})
_V3_HINT_TEMPLATES: Mapping[str, Mapping[str, str]] = MappingProxyType({
    "pre_advisory": MappingProxyType({
        "F.4": "Use {hint} for a narrower lookup.",
    }),
    "post_complete": MappingProxyType({
        "F.1": "Keep this result; avoid redundant scans outside {hint}.",
        "F.4": (
            "Reuse this output (do not re-run); next time use {hint} for a "
            "narrower lookup."
        ),
    }),
    "reply_or_stop": MappingProxyType({
        "F.4": "Use {hint} for a narrower lookup.",
    }),
})

#: V26 wording: each note names the next step.  Applied over every other
#: table, including the hint forms, for the subtypes listed.
_VERIFIED_TEMPLATES: Mapping[str, Mapping[str, str]] = MappingProxyType({
    "pre_advisory": MappingProxyType({
        "A.1": "This file is unchanged since the last read; use that result.",
        "B.1": "This write changes nothing; go on to the next change.",
        "C.1": "Change the inputs or the files first, then run this check.",
        "C.2": "Use the output of this step to choose a different approach.",
    }),
    "post_complete": MappingProxyType({
        "A.1": "This file is unchanged; use this result for the next step.",
        "B.1": "This write changed nothing; go on to the next change.",
        "C.1": "Use this result; run this check again after the next change.",
        "C.2": "Use the output of this step to choose a different approach.",
        "D.1": "Use this result in the next step.",
        "F.4": "Use this output; next time use a narrower direct lookup.",
    }),
    "post_failed_or_truncated": MappingProxyType({
        "A.1": "Previous call failed or was truncated; read a narrower range next.",
        "B.1": "Previous write failed or was truncated; adjust the change.",
        "C.1": (
            "Previous check failed or was truncated; fix what its output names, "
            "then run it."
        ),
        "C.2": (
            "Previous step failed or was truncated; use its output to choose a "
            "different approach."
        ),
        "F.2": "Previous edit failed or was truncated; adjust it to the current file.",
        "F.4": "Previous shell step failed or was truncated; adjust the command.",
    }),
    "reply_or_stop": MappingProxyType({
        "A.1": "Answer from the result you already have.",
        "B.1": "Answer from the current state of the files.",
        "C.1": "Report the last result of this check in the answer.",
        "C.2": "Report the last result of this step in the answer.",
    }),
})
_VERIFIED_HINT_TEMPLATES: Mapping[str, Mapping[str, str]] = MappingProxyType({
    "post_complete": MappingProxyType({
        "F.4": "Use this output; next time use {hint} for a narrower lookup.",
    }),
})

_V30_BLOCK_HINT_MAX_CHARS = 40
_V30_BLOCKED_PRE_PREFIX = "Policy block (not tool error)"
#: V30 ultra-short subtype-specific BLOCK_PRE bodies (opt-in via
#: ``v30_specific_block_wording``).  Each fits <=160 chars even with
#: ``(already blocked once)`` and a 32-char reference.
_V30_BLOCKED_PRE_TEMPLATES: Mapping[str, str] = MappingProxyType({
    "B.1": "write makes no change; move on.",
    "C.1": "same call failed; change inputs first.",
    "C.2": "prior step proved infeasible; try another way.",
    "E.1": "may exceed requested scope; verify first.",
    "E.2": "may violate a user constraint; verify first.",
    "E.3": "may edit state on a question; verify first.",
})
_V30_BLOCKED_PRE_HINT_TEMPLATES: Mapping[str, str] = MappingProxyType({
    "E.2": "may violate user constraint ({hint}); verify first.",
})


def v30_block_wording_texts() -> dict[str, str]:
    """Return all V30 subtype-specific BLOCK_PRE templates for digesting."""

    texts: dict[str, str] = {
        "prefix": _V30_BLOCKED_PRE_PREFIX,
        "hint_max_chars": str(_V30_BLOCK_HINT_MAX_CHARS),
    }
    for subtype, body in sorted(_V30_BLOCKED_PRE_TEMPLATES.items()):
        texts[f"plain:{subtype}"] = f"{_V30_BLOCKED_PRE_PREFIX}: {body}"
    for subtype, body in sorted(_V30_BLOCKED_PRE_HINT_TEMPLATES.items()):
        texts[f"hint:{subtype}"] = f"{_V30_BLOCKED_PRE_PREFIX}: {body}"
    return texts


def _clip_hint_for_v30_block(safe_hint: str | None) -> str | None:
    if safe_hint is None:
        return None
    if len(safe_hint) <= _V30_BLOCK_HINT_MAX_CHARS:
        return safe_hint
    clipped = safe_hint[:_V30_BLOCK_HINT_MAX_CHARS]
    if " " in clipped:
        word_clipped = clipped.rsplit(" ", 1)[0].rstrip(" .,;:-")
        if word_clipped:
            clipped = word_clipped
    clipped = clipped.rstrip(" .,;:-")
    if not clipped or _INTERNAL_CODE_RE.search(clipped) is not None:
        return None
    if _has_questioning_phrase(clipped):
        return None
    return clipped


def _resolve_execution_state(
    action: InterventionAction,
    execution_state: ExecutionState | str | None,
    stage: str | None,
) -> ExecutionState:
    if stage is not None and (
        not isinstance(stage, str) or stage not in _STAGES
    ):
        raise ValueError("invalid_stage")
    if execution_state is not None:
        if isinstance(execution_state, ExecutionState):
            return execution_state
        if isinstance(execution_state, str):
            try:
                return ExecutionState(execution_state)
            except ValueError:
                pass
        raise ValueError("invalid_execution_state")
    if action in _BLOCKING_ACTIONS:
        return ExecutionState.BLOCKED_PRE
    if action in _REMINDING_ACTIONS:
        if stage == "pre":
            return ExecutionState.PRE_ADVISORY
        if stage in {"reply", "turn_end"}:
            return ExecutionState.REPLY_OR_STOP
        return ExecutionState.POST_COMPLETE
    return ExecutionState.POST_COMPLETE


def _fill_hint(template: str, safe_hint: str | None) -> str:
    if safe_hint is None:
        return template
    if "{hint}" in template:
        return template.replace("{hint}", safe_hint)
    if template.endswith("."):
        return f"{template[:-1]} ({safe_hint})."
    return f"{template} ({safe_hint})."


def _compose_message(
    body: str, safe_ref: str | None, tail: str
) -> str:
    message = body if body.endswith(".") else f"{body}."
    if safe_ref is not None:
        message = f"{message} Reference: {safe_ref}."
    if tail:
        message = f"{message} {tail}"
    return message


def _blocked_pre_body_candidates(
    hit: NormalizedSubtype,
    *,
    repair: bool,
    policy_clarified: bool,
    safe_hint: str | None,
    v30_specific_block_wording: bool = False,
) -> list[str]:
    correction = (
        f" ({_SECOND_DENIAL_CORRECTION})" if repair else ""
    )
    subtype = hit.policy_subtype
    if v30_specific_block_wording:
        prefix = f"{_V30_BLOCKED_PRE_PREFIX}{correction}:"
        v30_candidates: list[str] = []
        v30_hint = _clip_hint_for_v30_block(safe_hint)
        hint_template = _V30_BLOCKED_PRE_HINT_TEMPLATES.get(subtype)
        if v30_hint is not None and hint_template is not None:
            v30_candidates.append(
                f"{prefix} {hint_template.replace('{hint}', v30_hint)}"
            )
        plain_body = _V30_BLOCKED_PRE_TEMPLATES.get(subtype)
        if plain_body is not None:
            v30_candidates.append(f"{prefix} {plain_body}")
        else:
            v30_candidates.append(
                f"{prefix} {_BLOCKED_PRE_TEMPLATES[subtype]}."
            )
        return v30_candidates
    subject = _SUBTYPE_DESCRIPTIONS[subtype]
    short_subject = _BLOCKED_PRE_TEMPLATES[subtype]
    candidates: list[str] = []
    if policy_clarified:
        if hit.major_class is BehaviorMajorClass.INTENT_DRIFT:
            extra = "respect the user's explicit constraint"
            primary = (
                f"This action was not executed{correction} "
                "(policy block, not an environment failure): "
                "it violates an explicit constraint in the user's request."
            )
        else:
            extra = "prior result stays in current context"
            primary = (
                f"This action was not executed{correction} "
                "(policy block, not an environment failure); "
                f"{extra}."
            )
        candidates.append(primary)
        candidates.append(
            f"Not executed{correction} (policy block, not an environment failure); "
            f"{extra}."
        )
        candidates.append(
            f"Not executed{correction} "
            "(policy block, not an environment failure)."
        )
        return candidates
    primary = (
        f"This action was not executed this time{correction}: {subject}."
    )
    if safe_hint is not None:
        candidates.append(f"{primary[:-1]} ({safe_hint}).")
    candidates.append(primary)
    candidates.append(
        f"Not executed{correction}: {short_subject}."
    )
    return candidates


def _non_block_body_candidates(
    state: ExecutionState,
    subtype: str,
    safe_hint: str | None,
    *,
    v3_wording: bool = False,
    verified_wording: bool = False,
) -> list[str]:
    if verified_wording:
        verified = _VERIFIED_TEMPLATES.get(state.value, {}).get(subtype)
        if verified is not None:
            hinted = _VERIFIED_HINT_TEMPLATES.get(state.value, {}).get(
                subtype, verified
            )
            return (
                [verified]
                if safe_hint is None
                else [_fill_hint(hinted, safe_hint), verified]
            )
    plain_map = _state_plain_templates(state)
    plain = plain_map[subtype]
    v3_plain = (
        _V3_PLAIN_TEMPLATES.get(state.value, {}).get(subtype)
        if v3_wording
        else None
    )
    if v3_plain is not None:
        plain = v3_plain
    candidates: list[str] = []
    if safe_hint is not None:
        hint_map = _STATE_HINT_TEMPLATES.get(state.value, {})
        hint_template = hint_map.get(subtype)
        if v3_wording:
            v3_hint = _V3_HINT_TEMPLATES.get(state.value, {}).get(subtype)
            if v3_hint is not None:
                hint_template = v3_hint
            elif v3_plain is not None:
                hint_template = None
        if hint_template is None:
            hint_body = _fill_hint(plain, safe_hint)
        else:
            hint_body = _fill_hint(hint_template, safe_hint)
        candidates.append(hint_body)
    candidates.append(plain)
    short_map = _SHORT_FALLBACK_TEMPLATES.get(state.value, {})
    short = short_map.get(subtype, plain)
    if short != plain:
        candidates.append(short)
    return candidates


def render_safe(
    hit: NormalizedSubtype,
    action: InterventionAction,
    *,
    ref: str | None,
    repair: bool,
    policy_clarified: bool = False,
    concrete_hint: str | None = None,
    execution_state: ExecutionState | str | None = None,
    prompt_style: PromptStyle = "direct_action",
    stage: str | None = None,
    v3_wording: bool = False,
    verified_wording: bool = False,
    v30_specific_block_wording: bool = False,
) -> str:
    """Render the model-visible body from bound fields only; never empty.

    The renderer supports the five explicit execution states (``blocked_pre``,
    ``pre_advisory``, ``post_complete``, ``post_failed_or_truncated`` and
    ``reply_or_stop``) and two A/B prompt styles.  When ``execution_state`` is
    omitted it is inferred from ``action`` and ``stage`` so legacy callers
    stay compatible.  Every template is a direct imperative/declarative
    statement with zero questioning phrases and zero internal code leaks.
    Messages are never hard-sliced: when a hint/reference/style tail would
    exceed 160 characters the renderer falls back through progressively
    shorter complete templates.  Observation renders a fixed, non-empty
    phrase but the governor never delivers it.
    """

    _validate_render_inputs(hit, action, repair)
    if (
        not isinstance(prompt_style, str)
        or prompt_style not in _PROMPT_STYLES
    ):
        raise ValueError("invalid_prompt_style")
    if not isinstance(v3_wording, bool):
        raise ValueError("invalid_v3_wording")
    if not isinstance(verified_wording, bool):
        raise ValueError("invalid_verified_wording")
    if not isinstance(v30_specific_block_wording, bool):
        raise ValueError("invalid_v30_specific_block_wording")
    state = _resolve_execution_state(action, execution_state, stage)

    subject = _SUBTYPE_DESCRIPTIONS[hit.policy_subtype]
    safe_ref = _trusted_reference(ref)
    safe_hint = _sanitize_concrete_hint(concrete_hint)

    if action is InterventionAction.OBSERVE_ONLY:
        return (
            f"Observation only for {subject}; "
            "no intervention was delivered."
        )

    style_group = (
        "pre"
        if state in {ExecutionState.PRE_ADVISORY}
        else "post"
    )
    tail = _PROMPT_STYLE_TAILS[style_group][prompt_style]

    if state is ExecutionState.BLOCKED_PRE:
        candidates = _blocked_pre_body_candidates(
            hit,
            repair=repair,
            policy_clarified=policy_clarified,
            safe_hint=safe_hint,
            v30_specific_block_wording=v30_specific_block_wording,
        )
    else:
        candidates = _non_block_body_candidates(
            state,
            hit.policy_subtype,
            safe_hint,
            v3_wording=v3_wording,
            verified_wording=verified_wording,
        )

    for body in candidates:
        message = _compose_message(body, safe_ref, tail)
        if len(message) <= _MAX_POST_PROMPT_CHARS:
            return message
    # Structured graceful degradation: keep the shortest complete body and
    # drop the optional style tail or reference cleanly -- never slice words.
    shortest = candidates[-1]
    for attempt_tail, attempt_ref in (
        ("", safe_ref),
        (tail, None),
        ("", None),
    ):
        message = _compose_message(shortest, attempt_ref, attempt_tail)
        if len(message) <= _MAX_POST_PROMPT_CHARS:
            return message
    return _compose_message(shortest, None, "")


def render_safe_with_meta(
    hit: NormalizedSubtype,
    action: InterventionAction,
    *,
    ref: str | None,
    repair: bool,
    policy_clarified: bool = False,
    concrete_hint: str | None = None,
    execution_state: ExecutionState | str | None = None,
    prompt_style: PromptStyle = "direct_action",
    stage: str | None = None,
    v3_wording: bool = False,
    verified_wording: bool = False,
    v30_specific_block_wording: bool = False,
) -> RenderResult:
    """Render one message and attach template version and digests."""

    message = render_safe(
        hit,
        action,
        ref=ref,
        repair=repair,
        policy_clarified=policy_clarified,
        concrete_hint=concrete_hint,
        execution_state=execution_state,
        prompt_style=prompt_style,
        stage=stage,
        v3_wording=v3_wording,
        verified_wording=verified_wording,
        v30_specific_block_wording=v30_specific_block_wording,
    )
    if v30_specific_block_wording:
        template_version = GOVERNANCE_TEMPLATE_VERSION_V30
        template_digest = hashlib.sha256(
            json.dumps(
                [governance_template_set_digest(), v30_block_wording_texts()],
                sort_keys=True,
                ensure_ascii=False,
            ).encode("utf-8")
        ).hexdigest()
    else:
        template_version = GOVERNANCE_TEMPLATE_VERSION
        template_digest = governance_template_set_digest()
    return RenderResult(
        message=message,
        template_version=template_version,
        template_set_digest=template_digest,
        render_digest=render_digest(message),
    )


def build_delivery_message(
    hit: NormalizedSubtype,
    action: InterventionAction,
    rationale: str,
) -> str:
    """Build the agent-facing message for one delivery; never empty.

    ``rationale`` stays in the signature for callers that pass the detector's
    explanation, but it is audit-only: the body is the controlled projection
    from :func:`render_safe` with no free field and no reference.
    """

    return render_safe(hit, action, ref=None, repair=False)
