"""Compatibility re-export of the core deny/cancel copy implementation.

The actual implementation lives in ``src.engine.agent_adapters.deny_text``;
this module re-exports it unchanged for existing ``harness.injection``
importers and contains no logic of its own.
"""

from src.engine.agent_adapters.deny_text import (
    DENY_TARGET_HEAD,
    DENY_TARGET_MAX,
    DENY_TARGET_TAIL,
    DenyKind,
    format_target,
    render_deny_text,
)

__all__ = [
    "DENY_TARGET_HEAD",
    "DENY_TARGET_MAX",
    "DENY_TARGET_TAIL",
    "DenyKind",
    "format_target",
    "render_deny_text",
]
