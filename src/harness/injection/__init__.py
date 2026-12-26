"""harness.injection — session-scoped prompt injection renderer.

Generates natural-language prompt injections that tell the LLM agent to
avoid redundant chains.  Injected at session scope (never writes global
files like CLAUDE.md or .claude/rules).
"""

from src.harness.injection.deny_text import render_deny_text
from src.harness.injection.renderer import (
    PromptInjection,
    render_profile_prompt_injection,
)

__all__ = [
    "PromptInjection",
    "render_deny_text",
    "render_profile_prompt_injection",
]
