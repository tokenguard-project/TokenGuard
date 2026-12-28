"""Pluggable AI coding agent CLI provider.

The ``AgenticEscalation`` production code path in
``src.engine.detection.redundancy.judge`` invokes an external AI coding agent
to resolve CANNOT_DECIDE verdicts. The provider is configurable: callers may
pass a provider instance, while the default implementation uses ``opencode``
for backward compatibility and can target another agent CLI through
constructor arguments or environment variables -- never by editing code.

This module provides the abstraction used by that call site: a minimal
``AgentCliProvider`` protocol (run one instruction, get back a
completed-process-shaped result) plus its configurable default implementation.
"""

from __future__ import annotations

import os
import shlex
import subprocess
from dataclasses import dataclass
from typing import Protocol

DEFAULT_BIN = "opencode"
DEFAULT_MODEL = "deepseek/deepseek-chat"
DEFAULT_CMD_TEMPLATE = '{bin} run -m {model} "{instruction}"'

ENV_BIN = "AGENT_PROVIDER_BIN"
ENV_MODEL = "AGENT_PROVIDER_MODEL"
ENV_CMD_TEMPLATE = "AGENT_PROVIDER_CMD_TEMPLATE"


@dataclass
class AgentRunResult:
    """Minimal, provider-agnostic shape of a completed agent CLI invocation."""

    returncode: int
    stdout: str
    stderr: str
    timed_out: bool = False


class AgentCliProvider(Protocol):
    """Runs one instruction through some external AI coding agent CLI."""

    def run(self, instruction: str, *, cwd: str, timeout_sec: int) -> AgentRunResult:
        ...


class CommandTemplateCliProvider:
    """Default provider: builds a shell command from a template and runs it.

    The template, binary, and model are all configuration -- nothing about
    ``opencode`` is baked into the calling code, only into this class's
    default values (kept for backward compatibility with the existing call
    site, which has historically assumed ``opencode`` was available).
    """

    def __init__(
        self,
        bin: str = DEFAULT_BIN,
        model: str = DEFAULT_MODEL,
        cmd_template: str = DEFAULT_CMD_TEMPLATE,
    ) -> None:
        self.bin = bin
        self.model = model
        self.cmd_template = cmd_template

    def build_command(self, instruction: str) -> str:
        return self.cmd_template.format(
            bin=self.bin, model=self.model, instruction=instruction
        )

    def run(self, instruction: str, *, cwd: str, timeout_sec: int) -> AgentRunResult:
        command = self.build_command(instruction)
        try:
            completed = subprocess.run(
                command,
                shell=True,
                cwd=cwd,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=timeout_sec,
            )
            return AgentRunResult(
                returncode=completed.returncode,
                stdout=completed.stdout or "",
                stderr=completed.stderr or "",
            )
        except subprocess.TimeoutExpired as exc:
            stdout = exc.stdout if isinstance(exc.stdout, str) else (exc.stdout or b"").decode(
                "utf-8", errors="replace"
            )
            stderr = exc.stderr if isinstance(exc.stderr, str) else (exc.stderr or b"").decode(
                "utf-8", errors="replace"
            )
            return AgentRunResult(
                returncode=-1, stdout=stdout, stderr=stderr, timed_out=True
            )


class ArgvCliProvider:
    """Provider variant for callers that already have an argv list (e.g. a
    resolved executable path plus explicit flags) rather than a shell
    command template -- avoids a shell round-trip and quoting concerns."""

    def __init__(self, argv_template: list[str]) -> None:
        """*argv_template* is a list of argv tokens; any token equal to the
        literal placeholder ``"{instruction}"`` is replaced with the actual
        instruction at run time."""
        self.argv_template = argv_template

    def run(self, instruction: str, *, cwd: str, timeout_sec: int) -> AgentRunResult:
        argv = [
            instruction if token == "{instruction}" else token
            for token in self.argv_template
        ]
        try:
            completed = subprocess.run(
                argv,
                cwd=cwd,
                capture_output=True,
                text=True,
                timeout=timeout_sec,
                check=False,
                encoding="utf-8",
                errors="replace",
            )
            return AgentRunResult(
                returncode=completed.returncode,
                stdout=completed.stdout or "",
                stderr=completed.stderr or "",
            )
        except subprocess.TimeoutExpired as exc:
            stdout = exc.stdout if isinstance(exc.stdout, str) else (exc.stdout or b"").decode(
                "utf-8", errors="replace"
            )
            stderr = exc.stderr if isinstance(exc.stderr, str) else (exc.stderr or b"").decode(
                "utf-8", errors="replace"
            )
            return AgentRunResult(
                returncode=-1, stdout=stdout, stderr=stderr, timed_out=True
            )
        except FileNotFoundError as exc:
            return AgentRunResult(returncode=-1, stdout="", stderr=str(exc))


def resolve_agent_provider(
    *,
    bin: str | None = None,
    model: str | None = None,
    cmd_template: str | None = None,
) -> AgentCliProvider:
    """Resolve which agent CLI provider to use.

    Precedence: explicit constructor argument > environment variable >
    default (``opencode``). Callers that want a specific provider instance
    (e.g. :class:`ArgvCliProvider` built from an already-resolved
    executable path) should construct it directly instead of calling this
    factory.
    """
    resolved_bin = bin or os.environ.get(ENV_BIN) or DEFAULT_BIN
    resolved_model = model or os.environ.get(ENV_MODEL) or DEFAULT_MODEL
    resolved_template = cmd_template or os.environ.get(ENV_CMD_TEMPLATE) or DEFAULT_CMD_TEMPLATE
    return CommandTemplateCliProvider(
        bin=resolved_bin, model=resolved_model, cmd_template=resolved_template
    )
