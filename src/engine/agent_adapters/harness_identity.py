"""Canonical harness identity and the locked version contract (J7, J18).

The metering entries accept exactly four canonical harness names: claude,
codex, opencode and dsh.  The locked version table lives here as the single
source every entry shares, so one physical attempt can never be accepted under
one spelling and rejected under another.

Versions are matched exactly -- never by prefix, range or semver ordering.
An unknown host has no canonical name and is rejected without guessing.

Only one historical alias is accepted: ``claude_code``.  It is not a guess;
the native Claude boundary emits it itself:

* ``src/engine/agent_adapters/claude_online.py`` puts
  ``"host": "claude_code"`` into the PendingCall and ReplayEvent source
  references (lines 261 and 382).
* ``src/engine/agent_adapters/claude.py`` writes
  ``agent_kind = "claude_code"`` (line 180), backed by
  ``AgentKind.CLAUDE_CODE`` in ``contracts.py``.
* ``src/app/backend/migrations/versions/c4d5e6f7a8b_add_agent_identity_columns.py``
  backfills that same label from ``otel_claude_code`` sessions.

The Codex, OpenCode and DSH adapters emit only their canonical host labels
(``codex.py``, ``opencode.py``, ``dsh.py``), so no further alias is added to
the locked harness contract. The user-plugin contract also recognizes
Antigravity, Cursor and the explicit Antigravity surface aliases below.
"""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType
from typing import Final

# The version table is the single, immutable source of truth.  A read-only
# mapping keeps the canonical names (its keys) and the exact locks (its
# values) from being mutated by any caller.
LOCKED_HARNESS_VERSIONS: Final[Mapping[str, frozenset[str]]] = (
    MappingProxyType(
        {
            "claude": frozenset({"2.1.335.0"}),
            "codex": frozenset({"0.160.0", "0.171.0"}),
            "opencode": frozenset({"2.1.2"}),
            "dsh": frozenset({"0.2.3-alpha.3"}),
        }
    )
)

# Formal experiment entry locks strictly to the 4 pinned binaries.
EXPERIMENT_LOCKED_HARNESS_VERSIONS: Final[Mapping[str, frozenset[str]]] = (
    MappingProxyType(
        {
            "claude": frozenset({"2.1.335.0"}),
            "codex": frozenset({"0.160.0"}),
            "opencode": frozenset({"2.1.2"}),
            "dsh": frozenset({"0.2.3-alpha.3"}),
        }
    )
)

EXPERIMENT_LOCKED_BINARY_SHA256: Final[Mapping[str, str]] = MappingProxyType(
    {
        "claude": "4aae08c238a535bc3671ef0d0745a18dafe5f237c008b33bbb48b7b27bfecd49",
        "codex": "fdda5fa3cf3fb3d000b876720742857676293e4315e4b045fae6f8bd7e866d1d",
        "opencode": "bffa56f2d179cb4d02007febd79c0874b696a11b23b36a56357c882abfe7aaaa",
        "dsh": "d35e3bd512c438ff509e4b0d0a39fc63d07076d340ea9d6a2a848c3a7c7e74ce",
    }
)

_HARNESS_ALIASES: Final[dict[str, str]] = {"claude_code": "claude"}

USER_PLUGIN_SUPPORTED_HOSTS: Final[frozenset[str]] = frozenset(
    {"claude", "codex", "dsh", "opencode", "antigravity", "cursor"}
)
USER_PLUGIN_PRODUCT_HOSTS: Final[tuple[str, ...]] = (
    "claude", "codex", "dsh", "antigravity", "cursor"
)
_USER_PLUGIN_ALIASES: Final[dict[str, str]] = {
    "claude_code": "claude",
    "agy": "antigravity",
    "antigravity_cli": "antigravity",
    "antigravity_ide": "antigravity",
}


def canonical_harness_name(value: object) -> str | None:
    """Return the canonical harness name for a known value, else ``None``.

    Only exact strings match.  Case, separators and surrounding whitespace are
    never normalized into a match.
    """
    if not isinstance(value, str):
        return None
    if value in LOCKED_HARNESS_VERSIONS:
        return value
    return _HARNESS_ALIASES.get(value)


def supports_harness_version(host: object, version: object) -> bool:
    """Return whether ``host`` is known and ``version`` is an exact lock."""
    canonical = canonical_harness_name(host)
    if canonical is None or not isinstance(version, str):
        return False
    return version in LOCKED_HARNESS_VERSIONS[canonical]


def supports_experiment_harness_version(host: object, version: object) -> bool:
    """Return whether ``host`` and ``version`` match the formal 4-host experiment lock."""
    canonical = canonical_harness_name(host)
    if canonical is None or not isinstance(version, str):
        return False
    return version in EXPERIMENT_LOCKED_HARNESS_VERSIONS[canonical]


def canonical_user_plugin_host(value: object) -> str | None:
    """Resolve an exact user-plugin host ID or an explicitly supported alias."""
    if not isinstance(value, str):
        return None
    if value in USER_PLUGIN_SUPPORTED_HOSTS:
        return value
    return _USER_PLUGIN_ALIASES.get(value)


def supports_user_plugin_version(host: object, version: object) -> bool:
    """Return whether ``host`` is supported in user-plugin mode and ``version`` is non-empty."""
    if canonical_user_plugin_host(host) is None:
        return False
    if not isinstance(version, str) or not version.strip():
        return False
    return True


__all__ = [
    "EXPERIMENT_LOCKED_BINARY_SHA256",
    "EXPERIMENT_LOCKED_HARNESS_VERSIONS",
    "LOCKED_HARNESS_VERSIONS",
    "USER_PLUGIN_PRODUCT_HOSTS",
    "USER_PLUGIN_SUPPORTED_HOSTS",
    "_USER_PLUGIN_ALIASES",
    "canonical_harness_name",
    "canonical_user_plugin_host",
    "supports_experiment_harness_version",
    "supports_harness_version",
    "supports_user_plugin_version",
]
