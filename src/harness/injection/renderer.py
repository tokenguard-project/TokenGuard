"""Session-scoped prompt injection renderer (CUR-INJECT).

Converts MCP risk query responses into natural-language prompt injections
that advise the LLM agent to avoid redundant behaviour.  The injection is
session-scoped — it returns text and metadata only, and MUST NOT write
persistent global files (CLAUDE.md, .claude/rules, .claude/settings.json).

Rules:
    - L1 produces no injection (observe-only).
    - L2 includes light advisory language.
    - L3/L4/L5 include progressively stronger directive language.
    - Always includes source pattern ids in metadata.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from src.engine.diagnosis.policies import RuntimePolicy
from src.harness.mcp.schemas import RedundantRiskQueryResponse
from src.harness.profile.session_profile import SessionRedundancyProfile


@dataclass
class PromptInjection:
    """A session-scoped prompt injection for the LLM agent.

    Attributes:
        lines: Injection text lines to prepend to the session context.
        source_count: How many risk nodes contributed to this injection.
        source_ids: Node/pattern ids that sourced the injection.
        level: The policy level this injection was rendered for.
    """

    lines: list[str] = field(default_factory=list)
    """Injection text lines (session-scoped, not written to disk)."""

    source_count: int = 0
    """Number of risk sources that contributed."""

    source_ids: list[str] = field(default_factory=list)
    """Node/pattern ids referenced in this injection."""

    level: str = "L1"


# Per-level injection templates (L1 produces nothing)
_LEVEL_HEADERS: dict[str, str] = {
    "L2": "[Token Saver L2 — Advisory]",
    "L3": "[Token Saver L3 — Balanced]",
    "L4": "[Token Saver L4 — Strict]",
    "L5": "[Token Saver L5 — Maximum Savings]",
}

_LEVEL_PREAMBLES: dict[str, str] = {
    "L2": (
        "You may notice repetitive behaviour patterns. "
        "Consider whether the next step is truly necessary before proceeding."
    ),
    "L3": (
        "Repetitive behaviour has been detected. "
        "Before executing the next tool call, confirm it "
        "adds new information and is not a duplicate of a prior step."
    ),
    "L4": (
        "CRITICAL: Redundant operations have been detected and automatically blocked. "
        "DO NOT retry the following chains. Use existing results or move to the "
        "next independent task."
    ),
    "L5": (
        "MAXIMUM SAVINGS MODE: Every step is being scrutinized for redundancy. "
        "Only execute steps that are strictly necessary. "
        "Prefer reusing prior results. DO NOT retry blocked chains."
    ),
}


def _collect_source_ids(response: RedundantRiskQueryResponse) -> list[str]:
    """Collect unique source node ids from the MCP response."""
    ids: list[str] = []
    seen: set[str] = set()
    for node in response.direct_hits:
        if node.node_id not in seen:
            seen.add(node.node_id)
            ids.append(node.node_id)
    for node in response.propagated_clear_candidates:
        if node.node_id not in seen:
            seen.add(node.node_id)
            ids.append(node.node_id)
    return ids


def _collect_chain_hints(response: RedundantRiskQueryResponse) -> list[str]:
    """Collect chain-level hints to avoid."""
    hints: list[str] = []
    for node in response.direct_hits:
        if node.chain_signature:
            hints.append(f"  - {node.chain_signature}: {node.reason}")
    return hints


def render_profile_prompt_injection(
    *,
    runtime_policy: RuntimePolicy,
    profile: SessionRedundancyProfile,
) -> PromptInjection:
    """Render the one-time injection that marks a session's entry into the
    future state.

    This is the primary future-state enforcement mechanism (the hook
    evaluator in ``pattern_hook.py`` is the fallback -- see that module's
    docstring). It is rendered ONCE, when the session enters the future
    state (see ``src.harness.skills.deploy_l1_l5``), from the session's own
    resolved redundancy profile only -- it does not query any live risk
    signal, because none exists yet: nothing has happened in the future
    state at the moment this injection is produced.

    The rendered text names each concrete target the session's history
    already confirmed redundant (:attr:`SessionRedundancyProfile.
    forbidden_targets`), using the warning sentences the profile already
    worded (:attr:`SessionRedundancyProfile.warning_lines`), so the agent
    can recognize its own past behavior and choose not to repeat it.

    Parameters:
        runtime_policy: The current intervention policy level. ``L1``
            (observe-only) produces no injection, matching
            the renderer's L1 rule.
        profile: This session's resolved redundancy profile.

    Returns:
        :class:`PromptInjection` with text lines and metadata. Always
        returns data only -- no filesystem side effects, and nothing is
        re-rendered or re-sent on subsequent turns.
    """
    level = runtime_policy.level

    if level == "L1":
        return PromptInjection(level="L1")

    if not profile.warning_lines:
        return PromptInjection(level=level)

    lines = [
        _LEVEL_HEADERS.get(level, "[Token Saver]"),
        (
            "This session has entered a constrained state. The following "
            "actions were already confirmed redundant earlier in this "
            "session and must not be repeated:"
        ),
        "",
    ]
    lines.extend(f"  - {line}" for line in profile.warning_lines)

    source_ids = [entry.target for entry in profile.forbidden_targets]

    return PromptInjection(
        lines=lines,
        source_count=len(source_ids),
        source_ids=source_ids,
        level=level,
    )
