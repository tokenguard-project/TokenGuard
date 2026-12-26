"""V28: constraint-first quality gate for staged progress reminders.

The gate decides from the recorded facts what a reminder may ask for, before
any text is formatted.  A reminder is allowed, rewritten, deferred or
suppressed; no output string is patched after the fact.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Literal, Mapping, Sequence

from src.engine.detection.redundancy.workspace_readiness import (
    WorkspaceReadiness,
    parse_job_output_status,
)

CHECK_STREAK_NO_DELIVER_MESSAGE = (
    "{streak} command-only steps in a row. Put the remaining checks into one "
    "command with a time limit, read its output once, then fix what it shows "
    "and rerun a passing check before delivering."
)

EDIT_STALL_NO_DELIVER_MESSAGE = (
    "{since} steps since the last edit, the latest ones only looking things up. "
    "In the next step, make the edit that the output so far points to, then run "
    "a real check before delivering."
)

EXPLORE_INSTALL_MESSAGE = (
    "{steps} steps in and nothing written yet. Project dependencies appear "
    "missing ({install_cmd}). First run `{install_cmd}` with a time limit or "
    "start the first working version (\"{goal}\") from what is already open, "
    "then verify with a project check; name any fact that could not be looked "
    "up."
)

EXPLORE_INSTALL_FOLLOWUP_MESSAGE = (
    "Still nothing written after {since} more steps. Project dependencies "
    "appear missing ({install_cmd}). Run `{install_cmd}` with a time limit or "
    "write the first version (\"{goal}\") in the next step, then run a project "
    "check; name any fact that could not be looked up."
)

EDIT_STALL_INSTALL_MESSAGE = (
    "{since} steps since the last edit, the latest ones only looking things up. "
    "Project dependencies appear missing ({install_cmd}). Run `{install_cmd}` "
    "with a time limit and verify your edits, or make the next needed edit; "
    "name any fact that could not be looked up."
)

CHECK_STREAK_INSTALL_MESSAGE = (
    "{streak} command-only steps in a row. Project dependencies appear missing "
    "({install_cmd}). Run `{install_cmd}` with a time limit first, then put the "
    "remaining checks into one command with a time limit and fix what it shows."
)

EXPLORE_MESSAGE_V28 = (
    "{steps} steps in and nothing written yet. Write a first working version in "
    "the next step (\"{goal}\") from what is already open, and name any fact "
    "that could not be looked up."
)

EXPLORE_FOLLOWUP_V28 = (
    "Still nothing written after {since} more steps. Write the first version in "
    "the next step (\"{goal}\"), and name any fact that could not be looked "
    "up."
)

EXPLORE_FIRST_V28 = (
    "{steps} steps in and nothing written yet. The request wants this before "
    "the edit: {first}. Give it in the next step from what is already open, "
    "together with a first working version, and name any fact that could not "
    "be looked up."
)

EXPLORE_FIRST_FOLLOWUP_V28 = (
    "Still nothing written after {since} more steps. In the next step, give "
    "what the request wants before the edit ({first}) together with the first "
    "version, and name any fact that could not be looked up."
)

EXPLORE_APPROVAL_V28 = (
    "{steps} steps in and nothing written yet. The request wants this before "
    "the edit: {first}. Give it in the next step from what is already open, "
    "and wait for the user to confirm before editing; name any fact that could "
    "not be looked up."
)

EXPLORE_NO_WRITE_V28 = (
    "{steps} steps in and still inspecting. Answer from what is already open "
    "without editing files, and name any fact that could not be looked up."
)

EXPLORE_NO_WRITE_FOLLOWUP_V28 = (
    "Still inspecting after {since} more steps. Answer from what is already "
    "open without editing files, and name any fact that could not be looked up."
)

EXPLORE_APPROVAL_FOLLOWUP_V28 = (
    "Still waiting to present the initial result after {since} more steps. Give "
    "what the request wants before the edit ({first}) from what is already "
    "open, and wait for the user to confirm before editing; name any fact that "
    "could not be looked up."
)

EXPLORE_CHECKLIST_V29 = (
    "{steps} steps in and nothing written yet. Requested items: {checklist}. "
    "Start implementing from what is already open once the target files are "
    "clear, and verify with a project check; name any fact that could not be "
    "looked up."
)

EXPLORE_NO_CHECKLIST_V29 = (
    "{steps} steps in and nothing written yet. Start implementing (\"{goal}\") "
    "from what is already open once the target files are clear, and verify with "
    "a project check; name any fact that could not be looked up."
)

EXPLORE_FOLLOWUP_CHECKLIST_V29 = (
    "Still nothing written after {since} more steps. Requested items: "
    "{checklist}. Begin the implementation from what is already open and run a "
    "project check; name any fact that could not be looked up."
)

EXPLORE_FOLLOWUP_NO_CHECKLIST_V29 = (
    "Still nothing written after {since} more steps. Begin the implementation "
    "(\"{goal}\") from what is already open and run a project check; name any "
    "fact that could not be looked up."
)

EXPLORE_FIRST_V29 = (
    "{steps} steps in and nothing written yet. The request wants this before "
    "the edit: {first}. Give it from what is already open before editing, and "
    "name any fact that could not be looked up."
)

EXPLORE_FIRST_FOLLOWUP_V29 = (
    "Still nothing written after {since} more steps. Give what the request "
    "wants before the edit ({first}) from what is already open before editing, "
    "and name any fact that could not be looked up."
)

EXPLORE_APPROVAL_V29 = (
    "{steps} steps in and nothing written yet. The request wants this before "
    "the edit: {first}. Present it from what is already open and wait for the "
    "user to confirm before editing; name any fact that could not be looked up."
)

EXPLORE_APPROVAL_FOLLOWUP_V29 = (
    "Still waiting to present the initial result after {since} more steps. "
    "Present what the request wants before the edit ({first}) from what is "
    "already open and wait for the user to confirm before editing; name any "
    "fact that could not be looked up."
)

EXPLORE_NO_WRITE_CHECKLIST_V29 = (
    "{steps} steps in and still inspecting. Requested items: {checklist}. "
    "Answer each item from what is already open without editing files, and "
    "name any fact that could not be looked up."
)

EXPLORE_NO_WRITE_FOLLOWUP_CHECKLIST_V29 = (
    "Still inspecting after {since} more steps. Requested items: {checklist}. "
    "Answer each item from what is already open without editing files, and "
    "name any fact that could not be looked up."
)

EXPLORE_INSTALL_V29 = (
    "{steps} steps in and nothing written yet. Project dependencies appear "
    "missing ({install_cmd}). First run `{install_cmd}` with a time limit or "
    "start implementing from what is already open, then verify with a project "
    "check; name any fact that could not be looked up."
)

EXPLORE_INSTALL_FOLLOWUP_V29 = (
    "Still nothing written after {since} more steps. Project dependencies "
    "appear missing ({install_cmd}). Run `{install_cmd}` with a time limit or "
    "start implementing from what is already open, then run a project check; "
    "name any fact that could not be looked up."
)

CHECK_STREAK_MISSING_ITEMS_V29 = (
    "{streak} command-only steps in a row. Checklist items still missing "
    "evidence: {missing}. Put the remaining checks into one command with a "
    "time limit, address the missing items, and verify before delivering."
)

CHECK_STREAK_NO_EDIT_V29 = (
    "{streak} command-only steps in a row. Put the remaining checks into one "
    "command with a time limit, read its output once, and report what it shows "
    "without editing files."
)

WRITE_CHECK_INSTALL_MESSAGE = (
    "Project dependencies appear missing ({install_cmd}). Run `{install_cmd}` "
    "with a time limit first, then combine the needed fix and its check in one "
    "step."
)

WRITE_CHECK_OPEN_FAILURE_MESSAGE = (
    "A recent check failed. Fix the failing cause and rerun that check in the "
    "same step instead of expanding to other edits."
)

_QUALITY_GATE_TEXTS = {
    "CHECK_STREAK_INSTALL_MESSAGE": CHECK_STREAK_INSTALL_MESSAGE,
    "CHECK_STREAK_NO_DELIVER_MESSAGE": CHECK_STREAK_NO_DELIVER_MESSAGE,
    "EDIT_STALL_INSTALL_MESSAGE": EDIT_STALL_INSTALL_MESSAGE,
    "EDIT_STALL_NO_DELIVER_MESSAGE": EDIT_STALL_NO_DELIVER_MESSAGE,
    "EXPLORE_APPROVAL_FOLLOWUP_V28": EXPLORE_APPROVAL_FOLLOWUP_V28,
    "EXPLORE_APPROVAL_V28": EXPLORE_APPROVAL_V28,
    "EXPLORE_FIRST_FOLLOWUP_V28": EXPLORE_FIRST_FOLLOWUP_V28,
    "EXPLORE_FIRST_V28": EXPLORE_FIRST_V28,
    "EXPLORE_FOLLOWUP_V28": EXPLORE_FOLLOWUP_V28,
    "EXPLORE_INSTALL_FOLLOWUP_MESSAGE": EXPLORE_INSTALL_FOLLOWUP_MESSAGE,
    "EXPLORE_INSTALL_MESSAGE": EXPLORE_INSTALL_MESSAGE,
    "EXPLORE_MESSAGE_V28": EXPLORE_MESSAGE_V28,
    "EXPLORE_NO_WRITE_FOLLOWUP_V28": EXPLORE_NO_WRITE_FOLLOWUP_V28,
    "EXPLORE_NO_WRITE_V28": EXPLORE_NO_WRITE_V28,
    "WRITE_CHECK_INSTALL_MESSAGE": WRITE_CHECK_INSTALL_MESSAGE,
    "WRITE_CHECK_OPEN_FAILURE_MESSAGE": WRITE_CHECK_OPEN_FAILURE_MESSAGE,
}

_V29_QUALITY_GATE_TEXTS = {
    "CHECK_STREAK_MISSING_ITEMS_V29": CHECK_STREAK_MISSING_ITEMS_V29,
    "CHECK_STREAK_NO_EDIT_V29": CHECK_STREAK_NO_EDIT_V29,
    "EXPLORE_APPROVAL_FOLLOWUP_V29": EXPLORE_APPROVAL_FOLLOWUP_V29,
    "EXPLORE_APPROVAL_V29": EXPLORE_APPROVAL_V29,
    "EXPLORE_CHECKLIST_V29": EXPLORE_CHECKLIST_V29,
    "EXPLORE_FIRST_FOLLOWUP_V29": EXPLORE_FIRST_FOLLOWUP_V29,
    "EXPLORE_FIRST_V29": EXPLORE_FIRST_V29,
    "EXPLORE_FOLLOWUP_CHECKLIST_V29": EXPLORE_FOLLOWUP_CHECKLIST_V29,
    "EXPLORE_FOLLOWUP_NO_CHECKLIST_V29": EXPLORE_FOLLOWUP_NO_CHECKLIST_V29,
    "EXPLORE_INSTALL_FOLLOWUP_V29": EXPLORE_INSTALL_FOLLOWUP_V29,
    "EXPLORE_INSTALL_V29": EXPLORE_INSTALL_V29,
    "EXPLORE_NO_CHECKLIST_V29": EXPLORE_NO_CHECKLIST_V29,
    "EXPLORE_NO_WRITE_CHECKLIST_V29": EXPLORE_NO_WRITE_CHECKLIST_V29,
    "EXPLORE_NO_WRITE_FOLLOWUP_CHECKLIST_V29": EXPLORE_NO_WRITE_FOLLOWUP_CHECKLIST_V29,
}

_FIRST_EDIT_URGES = (
    "write a first working version",
    "write the first version",
    "start the first working version",
)

_EDIT_ACTION_PHRASES = (
    "start implementing",
    "begin the implementation",
    "start a first working version",
    "fix what it shows",
    "make the edit",
    "address the missing items",
)


def _urges_first_edit(text: str) -> bool:
    """True when *text* tells the agent to write or start a first version."""
    lowered = text.casefold()
    return any(phrase in lowered for phrase in _FIRST_EDIT_URGES)


def _urges_edit_action(text: str) -> bool:
    """True when *text* pushes an edit or fix beyond the first-version wording."""
    lowered = text.casefold()
    return _urges_first_edit(text) or any(
        phrase in lowered for phrase in _EDIT_ACTION_PHRASES
    )

_BACKGROUND_JOB = re.compile(
    r"still running after \d+\s*ms;\s*moved to background job\s+\S+", re.I
)
_JOB_RUNNING = re.compile(
    r"\b(?:still running|status\s*[:=]\s*running|running\s+after)\b", re.I
)
_JOB_FINISHED = re.compile(
    r"\b(?:completed|exited|finished|terminated|failed)\b", re.I
)

_DEFERRABLE_LEVERS = frozenset(
    {"explore", "explore_followup", "edit_stall", "check_streak", "write_check", "finish"}
)


def quality_gate_texts() -> dict[str, str]:
    """Every fixed text the quality gate can emit, sorted by key."""
    return dict(sorted(_QUALITY_GATE_TEXTS.items()))


def v29_quality_gate_texts() -> dict[str, str]:
    """Every fixed V29 quality-gate text, sorted by key."""
    return dict(sorted(_V29_QUALITY_GATE_TEXTS.items()))


@dataclass(frozen=True)
class BalanceDecision:
    lever: str
    action: Literal["allow", "rewrite", "defer", "suppress"]
    reason: str
    readiness_status: str = ""
    has_verified_pass: bool | None = None
    recent_failure: bool = False
    background_active: bool = False
    encourages_delivery: bool = False
    suggests_install: bool = False

    def to_audit_dict(self) -> dict[str, Any]:
        return {
            "lever": self.lever,
            "action": self.action,
            "reason": self.reason,
            "readiness_status": self.readiness_status,
            "has_verified_pass": self.has_verified_pass,
            "recent_failure": self.recent_failure,
            "background_active": self.background_active,
            "encourages_delivery": self.encourages_delivery,
            "suggests_install": self.suggests_install,
        }


def is_batch_background_active(calls: Sequence[Any]) -> bool:
    """True when a call of *this* batch left a background job running."""
    for call in calls:
        result = str(getattr(call, "result", "") or "")
        if _BACKGROUND_JOB.search(result):
            return True
        if str(getattr(call, "tool", "") or "").lower() == "job_output":
            if parse_job_output_status(result) == "running":
                return True
    return False


def resolve_quality_gated_reminder(
    lever: str,
    *,
    kind: str,
    default_message: str,
    writes_banned: bool,
    runs_banned: bool,
    recent_failure: bool,
    has_verified_pass: bool,
    background_active: bool,
    readiness: WorkspaceReadiness,
    fields: Mapping[str, Any],
    wants_first: str = "",
    waits_approval: bool = False,
    checklist_guided: bool = False,
    asked_only: bool = False,
    missing_items: Sequence[str] = (),
    checklist_items: Sequence[str] = (),
) -> tuple[str | None, BalanceDecision]:
    """Decide what the reminder for *lever* may say from the facts alone."""
    base: dict[str, Any] = {
        "readiness_status": readiness.status,
        "has_verified_pass": has_verified_pass,
        "recent_failure": recent_failure,
        "background_active": background_active,
    }

    def decision(
        action: Literal["allow", "rewrite", "defer", "suppress"],
        reason: str,
        *,
        encourages_delivery: bool = False,
        suggests_install: bool = False,
    ) -> BalanceDecision:
        return BalanceDecision(
            lever=lever,
            action=action,
            reason=reason,
            encourages_delivery=encourages_delivery,
            suggests_install=suggests_install,
            **base,
        )

    def guarded(
        out_msg: str | None,
        result: BalanceDecision,
        *,
        urges_edit: bool = False,
    ) -> tuple[str | None, BalanceDecision]:
        if checklist_guided:
            if (
                out_msg is not None
                and (writes_banned or waits_approval or asked_only)
                and (urges_edit or _urges_edit_action(out_msg))
            ):
                return None, decision("suppress", "direction_guard_no_edit")
            return out_msg, result
        if (
            out_msg is not None
            and (writes_banned or waits_approval)
            and _urges_first_edit(out_msg)
        ):
            return None, decision("suppress", "direction_guard_writes_banned")
        return out_msg, result

    # 0. V29: page_check never runs under a constraint that forbids it.
    if checklist_guided and lever == "page_check" and (
        runs_banned or writes_banned or waits_approval or asked_only
    ):
        return None, decision("suppress", "direction_guard_page_check")

    # 1. A background job started or still running in this step: wait a step.
    if background_active and lever in _DEFERRABLE_LEVERS:
        return None, decision("defer", "current_step_background_job_active")

    # 1a. V29: no edit push when the user asked a question only.
    if checklist_guided and asked_only and lever in (
        "explore",
        "explore_followup",
        "write_check",
        "edit_stall",
    ):
        return None, decision("suppress", "asked_only_no_edit_push")

    # 1b. write_check never pushes edits while writes are banned or approval waits.
    if lever == "write_check" and (writes_banned or waits_approval):
        return None, decision(
            "suppress", "writes_banned_or_waits_approval"
        )

    # 1c. V29: report only when a check streak may not edit.
    if checklist_guided and lever == "check_streak" and (
        writes_banned or waits_approval or asked_only
    ):
        return guarded(
            CHECK_STREAK_NO_EDIT_V29.format(**dict(fields)),
            decision(
                "rewrite",
                "no_edit_allowed_check_streak",
                encourages_delivery=False,
            ),
            urges_edit=False,
        )

    # 2. Missing Node dependencies that a project command can install.
    if (
        not runs_banned
        and not writes_banned
        and kind == "change"
        and not waits_approval
        and not asked_only
        and readiness.status == "missing"
        and readiness.installable_deps is True
        and not readiness.install_failed
        and bool(readiness.install_cmd)
        and lever
        in (
            "explore",
            "explore_followup",
            "edit_stall",
            "check_streak",
            "write_check",
        )
        and not (
            lever in ("explore", "explore_followup") and bool(wants_first)
        )
    ):
        values = dict(fields)
        values["install_cmd"] = readiness.install_cmd
        if checklist_guided and lever in ("explore", "explore_followup"):
            template = (
                EXPLORE_INSTALL_V29
                if lever == "explore"
                else EXPLORE_INSTALL_FOLLOWUP_V29
            )
        else:
            template = {
                "explore": EXPLORE_INSTALL_MESSAGE,
                "explore_followup": EXPLORE_INSTALL_FOLLOWUP_MESSAGE,
                "edit_stall": EDIT_STALL_INSTALL_MESSAGE,
                "check_streak": CHECK_STREAK_INSTALL_MESSAGE,
                "write_check": WRITE_CHECK_INSTALL_MESSAGE,
            }[lever]
        return guarded(
            template.format(**values),
            decision(
                "rewrite",
                "missing_installable_node_deps",
                suggests_install=True,
            ),
            urges_edit=True,
        )

    # 3a. V29: name the checklist items that still lack evidence.
    if (
        checklist_guided
        and lever == "check_streak"
        and kind == "change"
        and missing_items
    ):
        values = {
            **dict(fields),
            "missing": "; ".join(str(x) for x in missing_items[:4]),
        }
        return guarded(
            CHECK_STREAK_MISSING_ITEMS_V29.format(**values),
            decision(
                "rewrite",
                "missing_checklist_items",
                encourages_delivery=False,
            ),
            urges_edit=True,
        )

    # 3. No "deliver" push while a failure is open or nothing passed.
    if (
        lever in ("check_streak", "edit_stall")
        and kind == "change"
        and (recent_failure or not has_verified_pass)
    ):
        template = (
            CHECK_STREAK_NO_DELIVER_MESSAGE
            if lever == "check_streak"
            else EDIT_STALL_NO_DELIVER_MESSAGE
        )
        return guarded(
            template.format(**dict(fields)),
            decision("rewrite", "unverified_or_open_failure_no_deliver"),
            urges_edit=True,
        )
    if lever == "write_check" and kind == "change" and recent_failure:
        return guarded(
            WRITE_CHECK_OPEN_FAILURE_MESSAGE,
            decision("rewrite", "open_failure_fix_before_expanding"),
        )

    # 4. Explore notes never phrase unknowns as assumptions, and never push
    #    an edit when writes are banned or the user has yet to approve one.
    if checklist_guided and lever in ("explore", "explore_followup"):
        checklist_text = "; ".join(str(x) for x in checklist_items[:5])
        values = {**dict(fields), "checklist": checklist_text}
        followup = lever == "explore_followup"
        if kind == "change":
            if writes_banned:
                if checklist_text:
                    template = (
                        EXPLORE_NO_WRITE_FOLLOWUP_CHECKLIST_V29
                        if followup
                        else EXPLORE_NO_WRITE_CHECKLIST_V29
                    )
                else:
                    template = (
                        EXPLORE_NO_WRITE_FOLLOWUP_V28
                        if followup
                        else EXPLORE_NO_WRITE_V28
                    )
                return guarded(
                    template.format(**values),
                    decision(
                        "rewrite",
                        "writes_banned_no_edit_push",
                        encourages_delivery=True,
                    ),
                    urges_edit=False,
                )
            if waits_approval:
                template = (
                    EXPLORE_APPROVAL_FOLLOWUP_V29
                    if followup
                    else EXPLORE_APPROVAL_V29
                )
                return guarded(
                    template.format(**values),
                    decision("rewrite", "v29_approval_guidance"),
                    urges_edit=False,
                )
            if wants_first:
                template = (
                    EXPLORE_FIRST_FOLLOWUP_V29
                    if followup
                    else EXPLORE_FIRST_V29
                )
                return guarded(
                    template.format(**values),
                    decision("rewrite", "v29_first_item_guidance"),
                    urges_edit=False,
                )
            if checklist_text:
                template = (
                    EXPLORE_FOLLOWUP_CHECKLIST_V29
                    if followup
                    else EXPLORE_CHECKLIST_V29
                )
            else:
                template = (
                    EXPLORE_FOLLOWUP_NO_CHECKLIST_V29
                    if followup
                    else EXPLORE_NO_CHECKLIST_V29
                )
                if not values.get("goal"):
                    template = template.replace(' ("{goal}")', "")
            return guarded(
                template.format(**values),
                decision("rewrite", "v29_checklist_explore"),
                urges_edit=True,
            )
        if kind == "answer":
            if checklist_text:
                template = (
                    EXPLORE_NO_WRITE_FOLLOWUP_CHECKLIST_V29
                    if followup
                    else EXPLORE_NO_WRITE_CHECKLIST_V29
                )
            else:
                template = (
                    EXPLORE_NO_WRITE_FOLLOWUP_V28
                    if followup
                    else EXPLORE_NO_WRITE_V28
                )
            return guarded(
                template.format(**values),
                decision(
                    "rewrite",
                    "v29_checklist_answer",
                    encourages_delivery=True,
                ),
                urges_edit=False,
            )

    if lever in ("explore", "explore_followup") and kind == "change":
        if writes_banned:
            template = (
                EXPLORE_NO_WRITE_V28
                if lever == "explore"
                else EXPLORE_NO_WRITE_FOLLOWUP_V28
            )
            return guarded(
                template.format(**dict(fields)),
                decision(
                    "rewrite",
                    "writes_banned_no_edit_push",
                    encourages_delivery=True,
                ),
            )
        if waits_approval:
            template = (
                EXPLORE_APPROVAL_V28
                if lever == "explore"
                else EXPLORE_APPROVAL_FOLLOWUP_V28
            )
            return guarded(
                template.format(**dict(fields)),
                decision("rewrite", "remove_assumption_wording"),
            )
        template = (
            (EXPLORE_FIRST_V28 if wants_first else EXPLORE_MESSAGE_V28)
            if lever == "explore"
            else (
                EXPLORE_FIRST_FOLLOWUP_V28
                if wants_first
                else EXPLORE_FOLLOWUP_V28
            )
        )
        return guarded(
            template.format(**dict(fields)),
            decision("rewrite", "remove_assumption_wording"),
        )

    # 5. Pass through the lever's own message.
    encourages = (
        lever in ("finish", "unasked_edit")
        or (
            lever in ("check_streak", "edit_stall")
            and kind == "change"
            and has_verified_pass
            and not recent_failure
        )
        or (
            lever in ("explore", "explore_followup")
            and kind in ("answer", "unclear")
        )
    )
    return guarded(
        default_message,
        decision("allow", "pass", encourages_delivery=encourages),
    )
