"""Context-hook configuration artifact renderer (FUT-HOOK-CTX-REG).

Pure data renderer, mirroring ``registration.py``'s no-write discipline: it
translates a call into a *would-be* Claude Code hook configuration — a
``settings.json`` fragment plus the shell command it would run — for
delivering a session's constraint text via ``additionalContext``. It NEVER
writes any file; the caller decides where (if anywhere) the fragment and
command go.

The command renders the text straight from the backend database
(``--db-url`` is part of the ``hook_runner_argv`` base), so there is no
content file whose path must stay fixed. The generated hook command is
identical for every event: the event name is read by the emitter from the
stdin payload, never baked into the command line.

``render_modern_context_hook_settings`` is the plan-based counterpart for the
modern adapter route: instead of profile/category inputs it consumes shared,
host-neutral :class:`InterventionPlan` objects and forwards only their
verified identity data (session, policy revision, per-plan finding ids) into
the hook argv. It renders configuration only — never text — and never
re-derives deny copy from categories or profiles.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from collections.abc import Sequence
from pathlib import Path

from src.engine.agent_adapters.contracts import (
    ActionIdentity,
    InterventionCapability,
    InterventionPlan,
)

# Reuse the registration module's argv validation, serialization and modern
# adapter key: Git Bash path normalization and the exact Claude/modern route
# must live in exactly one implementation — a copy here would drift and
# produce divergent command strings.
from src.harness.hooks.registration import (
    _MODERN_CLAUDE_ADAPTER_KEY,
    _serialize_argv,
    _validate_runner_argv,
)

_KNOWN_EVENTS = frozenset(
    {
        "SessionStart",
        "UserPromptSubmit",
        "PreToolUse",
        "PostToolUse",
        "PostToolUseFailure",
    }
)
# Tool-scoped events fire per tool call and carry a matcher; the rest are
# lifecycle/submission hooks and must not carry one.
_TOOL_SCOPED_EVENTS = frozenset(
    {"PreToolUse", "PostToolUse", "PostToolUseFailure"}
)
_DEFAULT_MAX_CHARS = 10000


@dataclass
class ContextHookConfigArtifact:
    """A would-be context-injection hook config, returned as data.

    Attributes:
        settings_json_fragment: A ``{"hooks": {...}}`` fragment shaped like
            Claude Code's ``settings.json``, one entry per requested event.
        hook_command: The shared shell command every configured event pipes
            through, invoking the context emitter.
        hook_runner_argv: The full argv vector for the hook command
            (executable/script plus the ``--hook-emit-context`` arguments,
            or ``--context-file`` in the legacy Line-A mode).
        context_file: The content-file path in the legacy Line-A mode; an
            empty string in the DB-backed mode.
        events: The deduplicated, order-preserved event list.
        session_scoped: Always ``True`` — same no-global-write guarantee as
            ``registration.py``.
    """

    settings_json_fragment: dict
    hook_command: str
    hook_runner_argv: list[str]
    context_file: str = ""
    events: list[str] = field(default_factory=list)
    session_scoped: bool = True


def render_context_hook_settings(
    *,
    hook_runner_argv: Sequence[str],
    profile_session_id: str | None = None,
    categories: Sequence[str] = ("idle_loop",),
    level: str = "L3",
    context_file: str | None = None,
    audit_log: str | None = None,
    max_chars: int = 10000,
    events: Sequence[str] = ("SessionStart", "UserPromptSubmit"),
) -> ContextHookConfigArtifact:
    """Render a would-be context-injection hook config artifact.

    Two mutually exclusive modes:

    - DB mode (the compiled v3 launch bundle): pass ``profile_session_id``.
      The command renders the constraint text straight from the backend
      database at trigger time; ``categories``/``level`` shape the render.
    - Legacy file mode (the Line-A evaluation carriers, which own a fixed
      content file the runner rewrites between rounds): pass
      ``context_file``. The command points at that file; only the file's
      content changes, so the settings stay byte-constant across rounds.
      This mode is kept byte-compatible with the pre-v3 renderer so Line A
      keeps running unmodified; product compile output never uses it.

    Parameters:
        hook_runner_argv: Absolute executable/script argv for the context
            emitter (``run_backend.py`` in DB mode; the emitter script
            itself in legacy mode). The ``--db-url`` base belongs here,
            already resolved by the caller.
        profile_session_id: The session whose redundancy profile is rendered
            at trigger time (DB mode).
        categories: Authorized constraint categories, one ``--category`` pair
            each, in stable order (DB mode).
        level: Constraint level used to render the text (DB mode).
        context_file: Absolute path of the legacy content file (legacy mode).
        audit_log: Optional absolute audit JSONL path passed to the emitter.
        max_chars: Injection char cap forwarded to the emitter only when it
            differs from the emitter's default (``10000``).
        events: Which hook events should trigger the emitter. Must be a
            non-empty subset of ``{SessionStart, UserPromptSubmit,
            PreToolUse, PostToolUse, PostToolUseFailure}``; order is
            preserved, duplicates removed. The default is SessionStart plus
            UserPromptSubmit: tool-scoped events are still allowed but unused,
            because a per-tool trigger can swallow the emission mid-turn.

    Returns:
        :class:`ContextHookConfigArtifact`. Nothing is written to disk.
    """
    if (profile_session_id is None) == (context_file is None):
        raise ValueError(
            "exactly one of profile_session_id (DB mode) or context_file "
            "(legacy Line-A mode) is required"
        )
    if audit_log:
        audit_path = Path(audit_log)
        if not audit_path.is_absolute():
            raise ValueError("audit_log must be an absolute path")

    events = list(dict.fromkeys(events))  # preserve order, dedupe
    if not events or any(event not in _KNOWN_EVENTS for event in events):
        raise ValueError(
            "events must be a non-empty subset of "
            "{SessionStart, UserPromptSubmit, PreToolUse, PostToolUse, "
            "PostToolUseFailure}"
        )

    runner = _validate_runner_argv(hook_runner_argv)
    if context_file is not None:
        return _render_legacy_file_mode(
            runner=runner,
            context_file=context_file,
            audit_log=audit_log,
            max_chars=max_chars,
            events=events,
        )

    assert profile_session_id is not None  # narrowed above
    if not profile_session_id.strip():
        raise ValueError("profile_session_id must not be blank")
    runner.extend(["--hook-emit-context", "--profile-session-id", profile_session_id])
    for category in dict.fromkeys(categories):
        runner.extend(["--category", category])
    runner.extend(["--level", level])
    if audit_log:
        runner.extend(["--audit-log", str(audit_path)])
    if max_chars != _DEFAULT_MAX_CHARS:
        runner.extend(["--max-chars", str(max_chars)])
    command = _serialize_argv(runner)

    hooks: dict[str, list[dict]] = {}
    for event in events:
        entry: dict = {}
        if event in _TOOL_SCOPED_EVENTS:
            entry["matcher"] = "*"
        entry["hooks"] = [{"type": "command", "command": command}]
        hooks[event] = [entry]

    return ContextHookConfigArtifact(
        settings_json_fragment={"hooks": hooks},
        hook_command=command,
        hook_runner_argv=runner,
        context_file="",
        events=events,
        session_scoped=True,
    )


def render_modern_context_hook_settings(
    *,
    plans: Sequence[InterventionPlan],
    hook_runner_argv: Sequence[str],
    audit_log: str | None = None,
    max_chars: int = 10000,
    events: Sequence[str] = ("SessionStart", "UserPromptSubmit"),
) -> ContextHookConfigArtifact:
    """Render a would-be context-injection hook config from validated Plans.

    Modern-route counterpart of :func:`render_context_hook_settings`: instead
    of profile/category inputs it consumes shared, host-neutral
    :class:`InterventionPlan` objects. Only the identity data already verified
    on each plan is written into the hook command — the session id, the policy
    revision and the per-plan finding id, in plan order. It renders argv and a
    settings fragment only; it never renders text and never re-derives deny
    copy from categories or profiles (categories, level and ``context_file``
    cannot even be passed in — the signature has no such parameters).

    Preflight runs in this fixed order and raises plain ``ValueError`` on any
    violation, mirroring ``render_modern_session_hook_config``:

      1. ``plans`` is non-empty and every plan carries exactly one target;
      2. every plan's ``adapter_key`` is exactly Claude Code / MODERN;
      3. every plan's ``required_capability`` is exactly PROMPT_CONTEXT;
      4. all plans agree on ``session_id`` and ``policy_revision``;
      5. every target has a non-blank finding id, action identity and
         deny_text, and no finding id or action identity is duplicated
         across plans;
      6. the runner argv, events and audit path pass the same validation
         rules as the legacy renderer.

    Returns:
        :class:`ContextHookConfigArtifact` in the DB-backed shape
        (``context_file`` stays ``""``). Nothing is written to disk and no
        context emitter, Planner, Store, profile or category renderer is
        invoked.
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
        if plan.required_capability is not InterventionCapability.PROMPT_CONTEXT:
            raise ValueError(
                f"plan {plan.plan_id!r} required_capability must be "
                f"{InterventionCapability.PROMPT_CONTEXT.value}, got "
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

    deduped_events = list(dict.fromkeys(events))  # preserve order, dedupe
    if not deduped_events or any(
        event not in _KNOWN_EVENTS for event in deduped_events
    ):
        raise ValueError(
            "events must be a non-empty subset of "
            "{SessionStart, UserPromptSubmit, PreToolUse, PostToolUse, "
            "PostToolUseFailure}"
        )

    runner = _validate_runner_argv(hook_runner_argv)
    runner.extend(
        [
            "--hook-emit-context",
            "--profile-session-id",
            plans[0].session_id,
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
        runner.extend(["--audit-log", str(audit_path)])
    if max_chars != _DEFAULT_MAX_CHARS:
        runner.extend(["--max-chars", str(max_chars)])
    command = _serialize_argv(runner)

    hooks: dict[str, list[dict]] = {}
    for event in deduped_events:
        entry: dict = {}
        if event in _TOOL_SCOPED_EVENTS:
            entry["matcher"] = "*"
        entry["hooks"] = [{"type": "command", "command": command}]
        hooks[event] = [entry]

    return ContextHookConfigArtifact(
        settings_json_fragment={"hooks": hooks},
        hook_command=command,
        hook_runner_argv=runner,
        context_file="",
        events=deduped_events,
        session_scoped=True,
    )


def _render_legacy_file_mode(
    *,
    runner: list[str],
    context_file: str,
    audit_log: str | None,
    max_chars: int,
    events: list[str],
) -> ContextHookConfigArtifact:
    """The Line-A file carrier, with an explicit variant (Phase 11 §1.2).

    The emitter dispatches on an explicit ``--adapter-variant`` and refuses
    to infer one, so the legacy argv carries ``--adapter-variant legacy``
    before ``--context-file`` — exactly once. The rest of the shape stays
    byte-compatible with the pre-v3 renderer: only the file's content
    changes between rounds, so the settings stay byte-constant. The emitter
    still accepts ``--context-file`` at runtime — this is the only producer
    of that flag.
    """
    context_path = Path(context_file)
    if not context_path.is_absolute():
        raise ValueError("context_file must be an absolute path")
    runner.extend(["--adapter-variant", "legacy"])
    runner.extend(["--context-file", str(context_path)])
    if audit_log:
        runner.extend(["--audit-log", str(Path(audit_log))])
    if max_chars != _DEFAULT_MAX_CHARS:
        runner.extend(["--max-chars", str(max_chars)])
    command = _serialize_argv(runner)

    hooks: dict[str, list[dict]] = {}
    for event in events:
        entry: dict = {}
        if event in _TOOL_SCOPED_EVENTS:
            entry["matcher"] = "*"
        entry["hooks"] = [{"type": "command", "command": command}]
        hooks[event] = [entry]

    return ContextHookConfigArtifact(
        settings_json_fragment={"hooks": hooks},
        hook_command=command,
        hook_runner_argv=runner,
        context_file=str(context_path),
        events=events,
        session_scoped=True,
    )
