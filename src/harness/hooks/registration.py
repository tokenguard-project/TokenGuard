"""Session-scoped hook configuration artifact renderer (FUT-HOOK-REG).

Translates a session's redundancy profile + runtime policy into a *would-be*
hook configuration — a Claude Code-shaped ``settings.json`` PreToolUse
fragment plus the shell command it would run. This is returned as data
(an artifact) for the caller to inspect, log, or write to a session-scoped
location; it is NEVER written to a global/user ``.claude/settings.json`` or
``CLAUDE.md`` by this module. That constraint mirrors
``src.harness.injection.renderer``'s "no persistent global files" rule.

The generated ``matcher`` intentionally covers the whole family of
tools that can touch a forbidden target (reads, writes, generic
execution) — routing ALL of them through the same evaluator. It is not a
matcher that itself denies anything; the actual allow/deny/ask/annotate
decision is made per-call by ``pattern_hook.evaluate_next_tool_call``
inside the hook command, using the session's ``ForbiddenSet``. This keeps
enforcement pattern-scoped rather than tool-scoped: no future task that
legitimately needs any of these tools is blocked by the matcher itself.
"""

from __future__ import annotations

import shlex
from dataclasses import dataclass
from collections.abc import Mapping, Sequence
from pathlib import Path

from src.engine.agent_adapters.contracts import (
    ActionIdentity,
    AdapterVariant,
    AgentAdapterKey,
    AgentKind,
    InterventionCapability,
    InterventionPlan,
)
from src.engine.diagnosis.policies import RuntimePolicy
from src.harness.profile.session_profile import SessionRedundancyProfile

# Broad, deliberately non-exclusionary: every tool family capable of
# producing a repeat_read_no_write / idle_loop_iter / kb_confirmed_chain
# pattern is routed to the evaluator. Nothing here decides "block"; see
# module docstring. The supervised MCP tool routes through the same
# evaluator: its command maps to the same Bash action identity.
_ROUTED_TOOL_MATCHER = (
    "Read|Grep|Glob|NotebookRead|Write|Edit|NotebookEdit|Bash|"
    "mcp__q_cleanup__supervised_execute"
)

_ALLOWED_BALANCE_BATCH2_MODES = ("shadow", "enforce")
_ALLOWED_BALANCE_IDENTITIES = ("strict", "core", "effective")

@dataclass
class SessionHookConfigArtifact:
    """A would-be session-scoped hook configuration, returned as data.

    Attributes:
        settings_json_fragment: A ``{"hooks": {"PreToolUse": [...]}}``
            fragment shaped like Claude Code's ``settings.json``. Callers
            may write this to a SESSION-scoped file of their own choosing;
            this module never writes it anywhere.
        hook_command: The shell command each matched tool call would pipe
            through, invoking ``src.harness.hooks.cli`` (pattern_hook's
            zero-threshold evaluator).
        pattern_summary: Human-readable summary of which concrete targets
            this session's profile contributes to enforcement, for
            display/audit purposes only.
        session_scoped: Always ``True`` — documents the no-global-write
            guarantee for callers/tests to assert on.
    """

    settings_json_fragment: dict
    hook_command: str
    hook_runner_argv: list[str]
    pattern_summary: list[str]
    session_scoped: bool = True


def render_session_hook_config(
    *,
    profile: SessionRedundancyProfile,
    runtime_policy: RuntimePolicy,
    hook_runner_argv: Sequence[str],
    selected_finding_ids: Sequence[str] = (),
    categories: Sequence[str] = (),
    audit_log: str | None = None,
    hook_options: Mapping[str, object] | None = None,
) -> SessionHookConfigArtifact:
    """Render a session-scoped PreToolUse hook config artifact.

    Parameters:
        profile: This session's redundancy profile — used only to produce
            the human-readable ``pattern_summary``; the hook command
            itself always re-derives its decision live via
            ``pattern_hook.evaluate_next_tool_call`` (never bakes a
            decision into the static config).
        runtime_policy: Current L1-L5 level, passed through to the hook
            command so the evaluator applies the right categorical gate.
        hook_runner_argv: Absolute executable/script argv for the backend
            hook evaluator.
        selected_finding_ids: The findings pinned into the hook command.
            Optional when *categories* authorizes by category instead.
        categories: Authorized categories, each forwarded as a pair of
            ``--category <c>`` arguments in stable order.
        hook_options: Optional balance-hook switches forwarded to the
            runner (``balance_rule1``, ``balance_batch2_mode``,
            ``balance_identity``, ``balance_readonly_head``). Values
            outside the compile request's enums raise ``ValueError``.

    Returns:
        :class:`SessionHookConfigArtifact`. Nothing is written to disk.
    """
    level = runtime_policy.level

    if level == "L1":
        # Observe-only: no hook is wired at all, matching the injection
        # renderer's L1 "no injection" rule.
        return SessionHookConfigArtifact(
            settings_json_fragment={"hooks": {}},
            hook_command="",
            hook_runner_argv=[],
            pattern_summary=[],
            session_scoped=True,
        )

    runner = _validate_runner_argv(hook_runner_argv)
    selected_ids = list(selected_finding_ids)
    selected_categories = list(dict.fromkeys(categories))
    if not selected_ids and not selected_categories:
        raise ValueError("selected_finding_ids or categories is required")
    if any(not finding_id.strip() for finding_id in selected_ids):
        raise ValueError("selected_finding_ids must not be empty or blank")
    runner.extend(["--profile-session-id", profile.session_id, "--level", level])
    for finding_id in selected_ids:
        runner.extend(["--finding-id", finding_id])
    for category in selected_categories:
        runner.extend(["--category", category])
    runner.extend(_balance_option_flags(hook_options or {}))
    if audit_log:
        audit_path = Path(audit_log)
        if not audit_path.is_absolute():
            raise ValueError("audit_log must be an absolute path")
        runner.extend(
            ["--audit-log", str(audit_path).replace("\\", "/")]
        )
    command = _serialize_argv(runner)

    hook_entry = {
        "matcher": _ROUTED_TOOL_MATCHER,
        "hooks": [{"type": "command", "command": command}],
    }
    fragment = {
        "hooks": {
            "PreToolUse": [hook_entry],
            "PostToolUse": [hook_entry],
            "PostToolUseFailure": [hook_entry],
        }
    }

    pattern_summary = [
        f"{entry.category} ({entry.fires_on}) -> {entry.target}"
        for entry in profile.forbidden_targets
    ]

    return SessionHookConfigArtifact(
        settings_json_fragment=fragment,
        hook_command=command,
        hook_runner_argv=runner,
        pattern_summary=pattern_summary,
        session_scoped=True,
    )


def _balance_option_flags(hook_options: Mapping[str, object]) -> list[str]:
    """Translate compile-request hook options into runner argv flags.

    Any batch-2 option turns the batch-2 route on (``--balance-batch2``);
    values outside the enums the compile request defines are rejected here
    so a malformed bundle can never reach the runner's own parser.
    """
    flags: list[str] = []
    if hook_options.get("balance_rule1") is True:
        flags.append("--balance-rule1")
    batch2_mode = hook_options.get("balance_batch2_mode")
    identity = hook_options.get("balance_identity")
    readonly_heads = hook_options.get("balance_readonly_head") or ()
    if batch2_mode is not None or identity is not None or readonly_heads:
        flags.append("--balance-batch2")
    if batch2_mode is not None:
        if batch2_mode not in _ALLOWED_BALANCE_BATCH2_MODES:
            raise ValueError(
                f"balance_batch2_mode must be one of {_ALLOWED_BALANCE_BATCH2_MODES}"
            )
        flags.extend(["--balance-batch2-mode", str(batch2_mode)])
    if identity is not None:
        if identity not in _ALLOWED_BALANCE_IDENTITIES:
            raise ValueError(
                f"balance_identity must be one of {_ALLOWED_BALANCE_IDENTITIES}"
            )
        flags.extend(["--balance-identity", str(identity)])
    for head in readonly_heads:
        flags.extend(["--balance-readonly-head", str(head)])
    return flags


def _validate_runner_argv(argv: Sequence[str]) -> list[str]:
    runner = list(argv)
    if not runner or any(not isinstance(arg, str) or not arg for arg in runner):
        raise ValueError("hook_runner_argv must contain a non-empty runner")
    executable = Path(runner[0])
    if not executable.is_absolute() or runner[0].lower() in {"python", "python.exe"}:
        raise ValueError("hook_runner_argv must start with an absolute executable")
    for arg in runner[1:]:
        if arg.lower().endswith((".py", ".exe")) and not Path(arg).is_absolute():
            raise ValueError("runner paths must be absolute")
    return runner


def _serialize_argv(argv: Sequence[str]) -> str:
    """Serialize an argv vector for Claude Code's command-hook shell.

    Claude Code dispatches command hooks through a POSIX shell even on
    Windows (normally Git Bash).  ``subprocess.list2cmdline`` therefore
    produces an invalid command there: Git Bash consumes the backslashes in
    paths such as ``D:\\Python\\python.exe``.  Normalize Windows separators
    before applying POSIX shell quoting so absolute executables, scripts and
    audit paths remain one argument each in every host shell.
    """
    return shlex.join([arg.replace("\\", "/") for arg in argv])


# The only adapter key the modern renderer accepts: Claude Code with the
# explicitly-named MODERN variant (spec §1.2 has no kind-only default).
_MODERN_CLAUDE_ADAPTER_KEY = AgentAdapterKey(AgentKind.CLAUDE_CODE, AdapterVariant.MODERN)


def render_modern_session_hook_config(
    *,
    plans: Sequence[InterventionPlan],
    runtime_policy: RuntimePolicy,
    hook_runner_argv: Sequence[str],
    audit_log: str | None = None,
) -> SessionHookConfigArtifact:
    """Render a session-scoped Claude hook artifact from validated Plans.

    Modern-route counterpart of :func:`render_session_hook_config`: instead of
    profile/category inputs it consumes shared, host-neutral
    :class:`InterventionPlan` objects. Only the identity data already verified
    on each plan is written into the hook command — the session id, the policy
    revision and the per-plan finding id. Deny copy is never re-derived here
    (the hook evaluator resolves it from the plan's own ``deny_text`` at
    decision time); categories, selected finding lists, balance-hook switches
    and profile objects cannot even be passed in — the signature has no such
    parameters.

    Preflight runs in this fixed order and raises plain ``ValueError`` on any
    violation:

      1. ``plans`` is non-empty and every plan carries exactly one target;
      2. every plan's ``adapter_key`` is exactly Claude Code / MODERN;
      3. every plan's ``required_capability`` is exactly PRE_TOOL_DENY;
      4. all plans agree on ``session_id`` and ``policy_revision``;
      5. every target has a non-blank finding id, action identity and
         deny_text, and no finding id or action identity is duplicated
         across plans;
      6. the runner argv and the audit path pass the same validation rules
         as the legacy renderer (absolute executable, absolute audit path).

    There is no L1 shortcut: this renderer always renders; the compile route
    decides whether to call it. ``--level`` is ``runtime_policy.level``
    verbatim.

    Returns:
        :class:`SessionHookConfigArtifact`. ``pattern_summary`` is derived
        ONLY from the validated plans — one ``"<finding_id> -> <action_id>"``
        entry per plan, in plan order — never from profile, category or deny
        text. Nothing is written to disk and no Planner, Store, deny renderer,
        deploy_constraints or delivery is invoked.
    """
    if not plans:
        raise ValueError("plans must not be empty")
    for plan in plans:
        if len(plan.targets) != 1:
            raise ValueError(
                f"plan {plan.plan_id!r} must carry exactly one target, "
                f"got {len(plan.targets)}"
            )
    for plan in plans:
        if plan.adapter_key != _MODERN_CLAUDE_ADAPTER_KEY:
            raise ValueError(
                f"plan {plan.plan_id!r} adapter_key must be "
                f"{_MODERN_CLAUDE_ADAPTER_KEY.agent_kind.value}/"
                f"{_MODERN_CLAUDE_ADAPTER_KEY.variant.value}, got "
                f"{plan.adapter_key.agent_kind.value}/"
                f"{plan.adapter_key.variant.value}"
            )
        if plan.required_capability is not InterventionCapability.PRE_TOOL_DENY:
            raise ValueError(
                f"plan {plan.plan_id!r} required_capability must be "
                f"{InterventionCapability.PRE_TOOL_DENY.value}, got "
                f"{plan.required_capability.value}"
            )
    session_ids = {plan.session_id for plan in plans}
    if len(session_ids) != 1:
        raise ValueError(
            f"all plans must share one session_id, got {sorted(session_ids)}"
        )
    revisions = {plan.policy_revision for plan in plans}
    if len(revisions) != 1:
        raise ValueError(
            f"all plans must share one policy_revision, got {sorted(revisions)}"
        )
    seen_findings: set[str] = set()
    seen_actions: set[ActionIdentity] = set()
    for plan in plans:
        target = plan.targets[0]
        if (
            not target.finding_id.strip()
            or not target.action.session_id.strip()
            or not target.action.action_id.strip()
            or not target.deny_text.strip()
        ):
            raise ValueError(
                f"plan {plan.plan_id!r} target needs non-blank finding_id, "
                "action identity and deny_text"
            )
        if target.finding_id in seen_findings:
            raise ValueError(
                f"finding_id {target.finding_id!r} appears in more than one plan"
            )
        if target.action in seen_actions:
            raise ValueError(
                f"action {target.action.action_id!r} is targeted more than once"
            )
        seen_findings.add(target.finding_id)
        seen_actions.add(target.action)

    runner = _validate_runner_argv(hook_runner_argv)
    runner.extend(
        [
            "--profile-session-id",
            plans[0].session_id,
            "--level",
            runtime_policy.level,
            "--adapter-variant",
            _MODERN_CLAUDE_ADAPTER_KEY.variant.value,
            "--policy-revision",
            plans[0].policy_revision,
        ]
    )
    for plan in plans:
        runner.extend(["--finding-id", plan.targets[0].finding_id])
    if audit_log:
        audit_path = Path(audit_log)
        if not audit_path.is_absolute():
            raise ValueError("audit_log must be an absolute path")
        runner.extend(
            ["--audit-log", str(audit_path).replace("\\", "/")]
        )
    command = _serialize_argv(runner)

    hook_entry = {
        "matcher": _ROUTED_TOOL_MATCHER,
        "hooks": [{"type": "command", "command": command}],
    }
    fragment = {
        "hooks": {
            "PreToolUse": [hook_entry],
            "PostToolUse": [hook_entry],
            "PostToolUseFailure": [hook_entry],
        }
    }

    pattern_summary = [
        f"{plan.targets[0].finding_id} -> {plan.targets[0].action.action_id}"
        for plan in plans
    ]

    return SessionHookConfigArtifact(
        settings_json_fragment=fragment,
        hook_command=command,
        hook_runner_argv=runner,
        pattern_summary=pattern_summary,
        session_scoped=True,
    )


# Balance followup (stages 2/3).  Off means these functions are never called
# and every artifact above stays byte-identical.  On, ONE runner per event
# does the passive bookkeeping and, inside, keeps the original matcher's
# scope for the evaluator -- so the tool events widen to every tool, and the
# user-message/session boundaries are added.  No parallel second Pre hook.
_FOLLOWUP_MODES = ("observe", "guide")
_FOLLOWUP_TOOL_EVENTS = ("PreToolUse", "PostToolUse", "PostToolUseFailure")
_FOLLOWUP_LIFECYCLE_EVENTS = ("SessionStart", "UserPromptSubmit")


def apply_followup_registration(
    artifact: SessionHookConfigArtifact,
    *,
    mode: str,
    state_path: str,
) -> SessionHookConfigArtifact:
    """Widen a modern a1 hook artifact into the one followup runner."""
    runner = list(artifact.hook_runner_argv)
    if not runner:
        raise ValueError("followup needs a rendered a1 runner")
    runner.extend(_followup_flags(mode, state_path))
    return _followup_artifact(runner, artifact.pattern_summary)


_SAFETY_GATE_MODES = ("observe", "apply")


def apply_safety_gate_registration(
    artifact: SessionHookConfigArtifact,
    *,
    mode: str,
) -> SessionHookConfigArtifact:
    """Append ``--safety-gate <mode>`` to a modern a1 runner.

    Off returns *artifact* itself, so every byte stays as rendered.  On, the
    runner's command is swapped in place wherever the artifact registered
    it; events, matchers and order are kept.
    """
    if mode == "off":
        return artifact
    if mode not in _SAFETY_GATE_MODES:
        raise ValueError(f"safety gate mode must be off or one of {_SAFETY_GATE_MODES}")
    runner = list(artifact.hook_runner_argv)
    if not runner:
        raise ValueError("safety gate needs a rendered a1 runner")
    runner.extend(["--safety-gate", mode])
    command = _serialize_argv(runner)
    hooks = {
        event: [
            {
                **entry,
                "hooks": [
                    {**hook, "command": command}
                    if hook.get("command") == artifact.hook_command
                    else dict(hook)
                    for hook in entry["hooks"]
                ],
            }
            for entry in entries
        ]
        for event, entries in artifact.settings_json_fragment["hooks"].items()
    }
    return SessionHookConfigArtifact(
        settings_json_fragment={"hooks": hooks},
        hook_command=command,
        hook_runner_argv=runner,
        pattern_summary=list(artifact.pattern_summary),
        session_scoped=artifact.session_scoped,
    )


def render_followup_hook_config(
    *,
    session_id: str,
    policy_revision: str,
    hook_runner_argv: Sequence[str],
    mode: str,
    state_path: str,
) -> SessionHookConfigArtifact:
    """The passive-only followup runner for a session without a1 findings.

    It names no finding, so the runner never evaluates anything: it only
    keeps the boundaries and the call/result ledger, and serves as the
    PreToolUse fallback carrier for text the supervised server armed.
    """
    if not session_id.strip() or not policy_revision.strip():
        raise ValueError("followup needs a session id and a policy revision")
    runner = _validate_runner_argv(hook_runner_argv)
    runner.extend(
        [
            "--profile-session-id",
            session_id,
            "--adapter-variant",
            _MODERN_CLAUDE_ADAPTER_KEY.variant.value,
            "--policy-revision",
            policy_revision,
        ]
    )
    runner.extend(_followup_flags(mode, state_path))
    return _followup_artifact(runner, [])


def _followup_flags(mode: str, state_path: str) -> list[str]:
    if mode not in _FOLLOWUP_MODES:
        raise ValueError(f"followup mode must be one of {_FOLLOWUP_MODES}")
    if not isinstance(state_path, str) or not Path(state_path).is_absolute():
        raise ValueError("followup state path must be an absolute path")
    return [
        "--balance-followup",
        mode,
        "--followup-state-path",
        state_path.replace("\\", "/"),
    ]


def _followup_artifact(
    runner: list[str], pattern_summary: Sequence[str]
) -> SessionHookConfigArtifact:
    command = _serialize_argv(runner)
    hook = {"type": "command", "command": command}
    hooks: dict[str, list[dict]] = {
        event: [{"matcher": "*", "hooks": [dict(hook)]}]
        for event in _FOLLOWUP_TOOL_EVENTS
    }
    for event in _FOLLOWUP_LIFECYCLE_EVENTS:
        hooks[event] = [{"hooks": [dict(hook)]}]
    return SessionHookConfigArtifact(
        settings_json_fragment={"hooks": hooks},
        hook_command=command,
        hook_runner_argv=runner,
        pattern_summary=list(pattern_summary),
        session_scoped=True,
    )
