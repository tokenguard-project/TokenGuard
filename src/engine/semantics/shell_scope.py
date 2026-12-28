"""Compatibility exports for the shared shell command classifier."""

from src.engine.semantics.shell_words import (
    CommandClass,
    _SCOPE_SUBCOMMANDS as _SUBCOMMANDS,
    _SCOPE_ASSIGNMENT as _ASSIGNMENT,
    _SCOPE_INFO as _INFO,
    _scope_subcommand as _subcommand,
    _scope_script_writes as _script_writes,
    _scope_git as _git,
    _scope_curl as _curl,
    _scope_segment as _segment,
    _COMMAND_RULES,
    classify_command,
)

_READ_ONLY = frozenset(name for name, (_, simple) in _COMMAND_RULES.items() if simple)


def e_command_class(command: str | None) -> CommandClass | None:
    return classify_command(command, scope="e")
