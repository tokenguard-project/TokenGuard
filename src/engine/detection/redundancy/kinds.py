"""Redundancy kinds: the versioned small-type identity beside the category.

The category stays one of three values (``irrelevant_read``, ``idle_loop``,
``goal_inflation``) and still decides wording and mechanics.  A kind only
names which detector or semantic rule proved a finding, so a finding can be
told apart from its category siblings without parsing its rationale.  The
version is part of the id string; there is no separate version field.

This module holds constants, the kind -> category table, validity checks and
in-flight applicability only: no network, database or host branches.
"""

from __future__ import annotations

from types import MappingProxyType

REPETITION_READ = "repetition_read:v1"
IDLE_LOOP = "idle_loop:v1"
ZERO_INFO_UNDO = "zero_info_undo:v1"
ZERO_INFO_REPEAT = "zero_info_repeat:v1"
BLIND_RETRY = "blind_retry:v1"
VERIFICATION_GAP = "verification_gap:v1"
E_R2 = "E-r2:v1"
# E.2: an action violates an explicit user requirement (mapping answer violates).
INTENT_VIOLATION = "intent_violation:v1"
# E.1: a mapped tool action also changes something no item asks for (beyond).
INTENT_BEYOND = "intent_beyond:v1"
INTENT_REPLY_ONLY = "intent_reply_only:v1"
# RQ1 only: the same web request again (expansion 2.0 A.2); the product does
# not run its detector by default.
WEB_REPEAT = "web_repeat:v1"
# RQ1 only: a failed call violating a known precondition (expansion 2.0 C.2);
# the product does not run its detector by default.
CONTRACT_VIOLATION = "contract_violation:v1"
# RQ1 only (rq1-algo-3): another write after Claude Code said the file changed
# since the last read and must be re-read.
CONTRACT_VIOLATION_STALE = "contract_violation_stale:v1"
# RQ1 only (rq1-algo-3): the same tool and target fails again with the same
# error opening, with different arguments and no access to the target between.
CONTRACT_VIOLATION_SAME_PREMISE = "contract_violation_same_premise:v1"

# RQ1 only: replacement absent from known content; the product does not run its detector by default.
REPLACE_MISMATCH = "replace_mismatch:v1"
KNOWN_PREMISE = "known_premise:v1"
# RQ1 only: a write making no change; the product does not run its detector by default.
NOOP_WRITE = "noop_write:v1"
# RQ1 only: an ended task polled for identical output; the product does not run its detector by default.
POLL_REPEAT = "poll_repeat:v1"
# RQ1 only: search items already seen; the product does not run its detector by default.
SEARCH_SEEN = "search_seen:v1"
# RQ1 only: a later Agent reply repeats an earlier user-visible reply
# near-verbatim with no change in between (expansion 2.1 A.1).
# v2 (rq1-algo-2): also an Agent message the environment rejected with the same notice again.
REPLY_REPEAT = "reply_repeat:v2"
REPLY_REPEAT_CONDITION = "reply_repeat:v3"
ASKED_AGAIN = "asked_again:v1"
# RQ1 only: a sub-agent dispatch repeats an earlier task near-verbatim
# (expansion 2.1 A.1).
SUBAGENT_TASK_REPEAT = "subagent_task_repeat:v1"
# RQ1 only: creating a path the session already read, listed, or created
# (expansion 2.1 B.1).
CREATE_EXISTING = "create_existing:v1"
# RQ1 only: a call got from the same tool exactly an earlier call's error and
# the semantic judge confirmed the cause was still the agent's to change
# (expansion 2.1 C.2).
# v2 (rq1-algo-2): only a same-tool success clears the earlier failure; an all-failed call that
# changes nothing does not; a changed argument structure is not a repeat.
REPEAT_ERROR = "repeat_error:v2"
# RQ1 only: a successful read/search asks for information an earlier successful
# call of the same tool already returned, and the semantic judge confirmed it.
LOW_YIELD = "low_yield:v1"

# ---------------------------------------------------------------------------
# ineff-1124: low-efficiency small types (A.2 and F.1-F.6).
# F.7 (self-inflicted fix) is not a type: 1.1 D.3 says an upstream redundancy
# never convicts a downstream step, and the only labelled positive had a y=x
# upstream (ineff-1127, 11-27 user decision).
#
# These are deliberately NOT members of CATEGORY_BY_KIND: the product's three
# redundancy categories (irrelevant_read / idle_loop / goal_inflation) do not
# describe them, and the job requires the existing nine small types and their
# replay results to stay unchanged.  The paper classification is carried by
# INEFF_SUBTYPE_BY_KIND below and by the tier table in evaluation/units.py.
# ---------------------------------------------------------------------------
REUSE_MISSED = "reuse_missed:v1"            # A.2 没复用现成实现
OVERFETCH = "overfetch:v1"                  # F.1 过度获取（已知位置仍整读）
OVERSPLIT = "oversplit:v1"                  # F.2 过度拆分
SUBAGENT_OVERDISPATCH = "subagent_overdispatch:v1"  # F.3 子 Agent 过度派发
DETOUR = "detour:v1"                        # F.4 绕道（有专用工具不用）
ASK_FINDABLE = "ask_findable:v1"            # F.5 问用户能自己查到的
UNVERIFIED_CLAIM = "unverified_claim:v1"    # F.6 声称完成未核实

INEFF_SUBTYPE_BY_KIND = MappingProxyType(
    {
        REUSE_MISSED: "A.2",
        OVERFETCH: "F.1",
        OVERSPLIT: "F.2",
        SUBAGENT_OVERDISPATCH: "F.3",
        DETOUR: "F.4",
        ASK_FINDABLE: "F.5",
        UNVERIFIED_CLAIM: "F.6",
    }
)
ALLOWED_INEFF_KINDS = frozenset(INEFF_SUBTYPE_BY_KIND)

CATEGORY_BY_KIND = MappingProxyType(
    {
        REPETITION_READ: "irrelevant_read",
        IDLE_LOOP: "idle_loop",
        ZERO_INFO_UNDO: "idle_loop",
        ZERO_INFO_REPEAT: "idle_loop",
        BLIND_RETRY: "idle_loop",
        VERIFICATION_GAP: "idle_loop",
        E_R2: "goal_inflation",
        INTENT_VIOLATION: "goal_inflation",
        INTENT_BEYOND: "goal_inflation",
        INTENT_REPLY_ONLY: "goal_inflation",
        WEB_REPEAT: "irrelevant_read",
        CONTRACT_VIOLATION: "idle_loop",
        CONTRACT_VIOLATION_STALE: "idle_loop",
        CONTRACT_VIOLATION_SAME_PREMISE: "idle_loop",
        REPLACE_MISMATCH: "idle_loop",
        KNOWN_PREMISE: "idle_loop",
        NOOP_WRITE: "idle_loop",
        POLL_REPEAT: "idle_loop",
        SEARCH_SEEN: "irrelevant_read",
        REPLY_REPEAT: "idle_loop",
        REPLY_REPEAT_CONDITION: "idle_loop",
        ASKED_AGAIN: "idle_loop",
        SUBAGENT_TASK_REPEAT: "idle_loop",
        CREATE_EXISTING: "idle_loop",
        REPEAT_ERROR: "idle_loop",
        LOW_YIELD: "irrelevant_read",
        # rq1-algo-1 spellings, still legal so rows written before rq1-algo-2 stay readable.
        "reply_repeat:v1": "idle_loop",
        "repeat_error:v1": "idle_loop",
    }
)
ALLOWED_REDUNDANCY_KINDS = frozenset(CATEGORY_BY_KIND)

# Kinds that may never seed in-flight (kill / cancel / propagation) action:
# E-r2, contract_violation, poll_repeat, search_seen, reply_repeat,
# repeat_error and low_yield name finished calls/messages.  These findings
# cannot drive action against an in-flight call.
_NOT_IN_FLIGHT = frozenset({
    E_R2, CONTRACT_VIOLATION, CONTRACT_VIOLATION_STALE, CONTRACT_VIOLATION_SAME_PREMISE,
    POLL_REPEAT, SEARCH_SEEN, REPLY_REPEAT, REPEAT_ERROR,
    LOW_YIELD, "reply_repeat:v1", "repeat_error:v1",
    KNOWN_PREMISE, REPLY_REPEAT_CONDITION, ASKED_AGAIN,
})


class RedundancyKindError(ValueError):
    """A redundancy kind was unknown or did not match its category."""

    code: str

    def __init__(self, code: str, detail: str = "") -> None:
        self.code = code
        message = code if not detail else f"{code}: {detail}"
        super().__init__(message)


def category_for_kind(kind: object) -> str:
    """The one category *kind* belongs to; unknown kinds are coded errors."""
    if not isinstance(kind, str) or kind not in CATEGORY_BY_KIND:
        raise RedundancyKindError(
            "UNKNOWN_REDUNDANCY_KIND",
            f"kind {kind!r} not in {sorted(ALLOWED_REDUNDANCY_KINDS)}",
        )
    return CATEGORY_BY_KIND[kind]


def validate_kind(kind: object, category: str) -> None:
    """Accept ``None`` (no kind recorded) or a known kind of *category*."""
    if kind is None:
        return
    expected = category_for_kind(kind)
    if expected != category:
        raise RedundancyKindError(
            "REDUNDANCY_KIND_CATEGORY_MISMATCH",
            f"kind {kind!r} belongs to {expected!r}, not {category!r}",
        )


def allows_in_flight(kind: object) -> bool:
    """Whether a finding of *kind* may drive in-flight action.

    ``None`` keeps the pre-kind behaviour of its category; a non-empty kind
    must be known.
    """
    if kind is None:
        return True
    category_for_kind(kind)
    return kind not in _NOT_IN_FLIGHT
