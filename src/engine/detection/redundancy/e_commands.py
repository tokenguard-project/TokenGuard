"""Compatibility exports: the E command scope now lives in src.engine.semantics.shell_scope."""

from src.engine.semantics.shell_scope import (  # noqa: F401
    _READ_ONLY,
    _SUBCOMMANDS,
    _ASSIGNMENT,
    _INFO,
    _subcommand,
    _script_writes,
    _git,
    _curl,
    _segment,
    e_command_class,
)
