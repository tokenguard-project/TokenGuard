"""Build the strict plan ForbiddenSet shared by every host's modern gate.

One implementation for Claude's modern hook and the OpenClaw runtime: exact
single-target plans and the structured confirmation map in, the strict
:class:`ForbiddenSet` out -- never categories, profiles or legacy JSON.  A
kind-less plan enters its category group, a kind-tagged plan only its kind
group; the deny text is always the plan's (or the confirmation's) own.
"""

from __future__ import annotations

from src.engine.agent_adapters.deny_text import DenyTextContractError, fires_on_for
from src.harness.hooks.pattern_hook import ForbiddenSet, PatternHookContractError


def build_plan_forbidden_set(
    plans,
    confirmed,
    *,
    category_unmapped_code: str,
) -> ForbiddenSet:
    """The strict ForbiddenSet for *plans* and the *confirmed* map.

    *category_unmapped_code* is the calling host's own error code for a
    category with no fires_on mechanic; every other deny-text contract error
    keeps its shared code.
    """
    forbidden_set = ForbiddenSet(strict_plan_text=True)
    for plan in plans:
        target = plan.targets[0]
        # The same shared table the planner rendered each plan's deny kind
        # from, so the strict set stays mechanic-true to its plans.
        try:
            mechanic = fires_on_for(target.category, target.kind)
        except DenyTextContractError as exc:
            if exc.code != "UNKNOWN_FIRES_ON_CATEGORY":
                raise PatternHookContractError(exc.code, str(exc)) from None
            raise PatternHookContractError(
                category_unmapped_code,
                f"category {target.category!r} has no modern fires_on mechanic",
            ) from None
        if target.kind is None:
            forbidden_set.by_category.setdefault(target.category, set()).add(
                target.action.action_id
            )
            forbidden_set.fires_on[target.category] = mechanic
        else:
            # A kind-tagged plan enters only its kind group; wording and
            # matching still follow its category.
            forbidden_set.by_kind.setdefault(target.kind, set()).add(
                target.action.action_id
            )
            forbidden_set.category_by_kind[target.kind] = target.category
            forbidden_set.fires_on_by_kind[target.kind] = mechanic
        forbidden_set.plan_deny_text_by_target[target.action.action_id] = (
            target.deny_text
        )
    for identity, confirmed_target in confirmed.items():
        # The structured row's deny_text is the confirmation's only voice on
        # the modern route; pattern_hook's strict mode reads exactly this map.
        forbidden_set.plan_deny_text_by_target[identity] = (
            confirmed_target.deny_reason
        )
        forbidden_set.confirmed[identity] = confirmed_target
    return forbidden_set


__all__ = ["build_plan_forbidden_set"]
