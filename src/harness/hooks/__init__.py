"""harness.hooks — forbidden-set hook evaluator and CLI.

Evaluates hook events (PreToolUse, etc.) against the session's own
resolved redundancy profile and returns a decision: allow, deny, ask, or
annotate. This is the FALLBACK enforcement mechanism for the future
state — the PRIMARY mechanism is the one-time prompt injection rendered
by ``src.harness.injection.renderer.render_profile_prompt_injection`` when
the session enters the future state. See ``pattern_hook.py``'s module
docstring for why the evaluator asks a direct forbidden-set membership
question rather than replaying the current-state killer's judgment.

Includes a stdio-based CLI for integration with external hook systems. No
real hook *registration* is performed here — see ``registration.py`` for
producing a session-scoped hook config artifact. This module only
evaluates.
"""

_LAZY_PATTERN_HOOK_EXPORTS = frozenset(
    {
        "ForbiddenSet",
        "HookDecision",
        "HookInput",
        "HookOutput",
        "SessionLedger",
        "call_signature",
        "evaluate_next_tool_call",
    }
)


def __getattr__(name: str):
    """Lazily resolve pattern_hook exports so hook CLI cold starts stay stdlib-only."""
    if name in _LAZY_PATTERN_HOOK_EXPORTS:
        from src.harness.hooks import pattern_hook  # noqa: PLC0415

        value = getattr(pattern_hook, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def cli_main(*args, **kwargs):
    """Load the CLI entry point lazily to keep profile imports acyclic."""
    from src.harness.hooks.cli import main

    return main(*args, **kwargs)

__all__ = [
    "ForbiddenSet",
    "HookDecision",
    "HookInput",
    "HookOutput",
    "SessionLedger",
    "call_signature",
    "cli_main",
    "evaluate_next_tool_call",
]
