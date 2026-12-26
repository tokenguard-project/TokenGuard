"""L1-L5 deploy skill: level x profile -> this-session's constraint set.

This is the linchpin the specs call for (``docs/specs/
07-future-constraints-L1-L5.md`` §0, ``harness/04-agent-and-skill.md``): the
piece that merges "how tight" (the user-selected L1-L5 level, a categorical
dispatch key) with "what, specifically" (this session's own redundancy
profile + KB hits) into a concrete, session-scoped constraint bundle.

It performs no judgment of its own — every decision it packages was already
made by:
    - ``session_profile.build_session_redundancy_profile`` (resolves this
      session's own confirmed-redundant findings to concrete targets,
      zero-threshold)
    - ``injection.renderer.render_profile_prompt_injection`` (categorical
      per-level templates)
    - ``hooks.registration.render_session_hook_config`` (categorical
      per-level gate)

This module's only job is assembly + a single categorical gate: which
skill actions this level enables. No new numbers are introduced here.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from sqlalchemy.orm import Session

from src.engine.diagnosis.policies import RuntimePolicy, validate_level
from src.harness.hooks.pattern_hook import ForbiddenSet
from src.harness.hooks.registration import (
    SessionHookConfigArtifact,
    render_session_hook_config,
)
from src.harness.injection.renderer import PromptInjection
from src.harness.profile.session_profile import (
    SessionRedundancyProfile,
    _template_warning_lines,
    build_session_redundancy_profile,
)

# Which advisory skill actions this level enables — a categorical gate
# mirroring spec 06 §2's per-level "skill" row exactly (L1/L2 never
# trigger; L3 triggers root-cause-summary; L4 adds disposal-plan; L5 adds
# pattern-persist). Not a threshold: it's a fixed lookup by level label.
_SKILL_ACTIONS_BY_LEVEL: dict[str, list[str]] = {
    "L1": [],
    "L2": [],
    "L3": ["root-cause-summary"],
    "L4": ["root-cause-summary", "disposal-plan"],
    "L5": ["root-cause-summary", "disposal-plan", "pattern-persist"],
}


@dataclass
class SessionConstraintBundle:
    """This session's fully assembled future-state constraint set.

    Attributes:
        session_id: The session this bundle was deployed for.
        level: The L1-L5 level this bundle was assembled at.
        profile: The session's redundancy profile that drove
            personalization.
        forbidden_set: The flat, concrete forbidden-behavior set derived
            from ``profile`` (see ``SessionRedundancyProfile.
            to_forbidden_set``), for the hook fallback to consult.
        prompt_injection: The one-time, session-scoped prompt injection
            rendered when the session enters the future state (the
            PRIMARY enforcement mechanism -- see
            ``injection.renderer.render_profile_prompt_injection``).
        hook_config: Rendered, session-scoped hook config artifact (the
            FALLBACK enforcement mechanism; never written to a global
            file by this module or its callees).
        skill_actions: Advisory skill actions enabled at this level.
        selected_finding_ids: The exact client selection compiled into every
            artifact in this bundle.
        unresolved_finding_ids: Selected findings that could not be resolved
            to concrete profile targets.
    """

    session_id: str
    level: str
    profile: SessionRedundancyProfile
    forbidden_set: ForbiddenSet
    prompt_injection: PromptInjection
    hook_config: SessionHookConfigArtifact
    skill_actions: list[str] = field(default_factory=list)
    selected_finding_ids: list[str] = field(default_factory=list)
    unresolved_finding_ids: list[str] = field(default_factory=list)


def deploy_constraints(
    db: Session,
    session_id: str,
    level: str,
    *,
    selected_finding_ids: Sequence[str] = (),
    categories: Sequence[str] = (),
    hook_runner_argv: Sequence[str],
    audit_log: str | None = None,
    hook_options: Mapping[str, object] | None = None,
) -> SessionConstraintBundle:
    """Assemble the full future-state constraint bundle for *session_id* at
    *level*, once, at the moment the session enters the future state.

    Parameters:
        db: Active DB session.
        session_id: The session to personalize constraints for.
        level: One of ``"L1"``-``"L5"``.
        selected_finding_ids: The exact findings selected by the client.
            Optional when *categories* names the authorized categories
            instead.
        categories: Authorized redundancy categories. When given, the
            profile's forbidden targets are narrowed to these categories
            and the hook is authorized per category (live findings in an
            authorized category stay enforced).
        hook_runner_argv: Absolute backend runner argv for the session hook.
        audit_log: Optional absolute path for hook audit events.
        hook_options: Optional balance-hook switches forwarded to the
            rendered hook command.

    Returns:
        :class:`SessionConstraintBundle` with every mechanism gated
        consistently by the same categorical level.
    """
    selected_level = validate_level(level)
    selected_ids = list(dict.fromkeys(selected_finding_ids))
    selected_categories = tuple(dict.fromkeys(categories))
    if not selected_ids and not selected_categories:
        raise ValueError("selected_finding_ids or categories is required")
    if any(not finding_id.strip() for finding_id in selected_ids):
        raise ValueError("selected_finding_ids must not be blank")

    runtime_policy = RuntimePolicy(level=selected_level)
    profile = build_session_redundancy_profile(
        db,
        session_id,
        selected_finding_ids=selected_ids or None,
        word_warnings=False,
    )
    if selected_categories:
        profile.forbidden_targets = [
            entry
            for entry in profile.forbidden_targets
            if entry.category in selected_categories
        ]
    unresolved_ids = list(profile.unresolved_finding_ids)
    if unresolved_ids:
        raise ValueError(
            "selected_finding_ids contains unresolved findings: "
            + ", ".join(unresolved_ids)
        )

    # Client compilation is deterministic and must not call the profile's
    # LLM wording layer. The public prompt renderer consumes these template
    # lines just like it consumes the normal profile warnings.
    profile.warning_lines = _template_warning_lines(profile.forbidden_targets)
    forbidden_set = profile.to_forbidden_set()

    # The v3 launch bundle retired the profile prompt injection as a carrier:
    # its only static text is B2_STANDING_GUIDANCE, injected at compile time.
    # The field stays for structural compatibility, deliberately empty.
    prompt_injection = PromptInjection(lines=[])
    hook_config = render_session_hook_config(
        profile=profile,
        runtime_policy=runtime_policy,
        hook_runner_argv=hook_runner_argv,
        selected_finding_ids=selected_ids,
        categories=selected_categories,
        audit_log=audit_log,
        hook_options=hook_options,
    )
    skill_actions = list(_SKILL_ACTIONS_BY_LEVEL.get(runtime_policy.level, []))

    return SessionConstraintBundle(
        session_id=session_id,
        level=selected_level,
        profile=profile,
        forbidden_set=forbidden_set,
        prompt_injection=prompt_injection,
        hook_config=hook_config,
        skill_actions=skill_actions,
        selected_finding_ids=selected_ids,
        unresolved_finding_ids=unresolved_ids,
    )
