"""T8-04R: installed harness version for one launcher-selected executable.

The launcher has already selected one absolute local executable.  This module
answers exactly one question about it: which locked build does the command
``<executable> --version`` report?

The probe runs exactly that one fixed argv with ``shell=False``,
``stdin=subprocess.DEVNULL``, the executable parent as the fixed working
directory and one finite timeout.  It never searches ``PATH``, never installs,
downloads or retries and never starts a harness session.  That fixed command is
the only process this module launches; the module makes no claim about what the
selected program may do internally.

Output matching uses the single lock table in
``src.engine.agent_adapters.harness_identity`` and keeps no second copy:

* Claude prints its documented display name and dotted version.  The lock
  stores the Windows PE ProductVersion, whose only known difference is the
  trailing zero revision, so the display form is derived from that one lock.
* Codex prints the native ``codex-cli`` name followed by one locked build.
* OpenCode and DSH print the bare locked version.  A host-name prefix is not
  accepted because no authoritative source proves that the native CLI emits it.

The returned record is small and immutable: host, version and executable.  It
is not proof by itself, because a Python object cannot show that a process ran.
The runner must call :func:`probe_harness_version` with the selected executable
instead of trusting a caller-authored version or evidence mapping.
"""

from __future__ import annotations

import math
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from src.engine.agent_adapters.harness_identity import (
    LOCKED_HARNESS_VERSIONS,
    canonical_harness_name,
)

__all__ = [
    "DEFAULT_TIMEOUT_SECONDS",
    "HarnessVersionEvidence",
    "HarnessVersionProbeError",
    "probe_dsh_node_version",
    "probe_harness_version",
]

DEFAULT_TIMEOUT_SECONDS: Final = 5.0
_VERSION_ARGUMENT: Final = "--version"

# Output shapes, all derived from the one lock table at match time.
_CLAUDE_DISPLAY_SUFFIX: Final = " (Claude Code)"
_CLAUDE_TRAILING_REVISION: Final = "0"
_CODEX_NATIVE_PREFIX: Final = "codex-cli "
_OPENCODE_NATIVE_PREFIX: Final = "opencode v"

# On Windows a batch file can be routed through the system shell even when
# ``shell=False`` is requested.  A shell host is likewise not a harness
# executable, so both templates are refused before the command is built.
_REJECTED_SUFFIXES: Final = frozenset({".bat", ".cmd"})
_REJECTED_NAMES: Final = frozenset({"cmd.exe", "powershell.exe", "pwsh.exe"})


class HarnessVersionProbeError(RuntimeError):
    """One probe attempt did not produce locked, unambiguous evidence."""

    def __init__(self, code: str, detail: str = "") -> None:
        self.code = code
        self.detail = detail
        super().__init__(code if not detail else f"{code}: {detail}")


@dataclass(frozen=True)
class HarnessVersionEvidence:
    """Small immutable record of one probe call: host, version, executable."""

    host: str
    version: str
    executable: str


def _validated_executable(executable: object) -> Path:
    """Return the caller's absolute local file, or refuse before running."""

    if isinstance(executable, bool) or not isinstance(executable, (str, Path)):
        raise HarnessVersionProbeError(
            "invalid_executable", f"executable={executable!r}"
        )
    if isinstance(executable, str) and not executable.strip():
        raise HarnessVersionProbeError(
            "invalid_executable", "executable is empty"
        )
    path = Path(executable)
    raw = str(path)
    if not path.is_absolute():
        raise HarnessVersionProbeError(
            "invalid_executable", f"executable={raw!r} is not absolute"
        )
    # A UNC or double-slash path can reach another machine; the launcher
    # contract is one local absolute executable.
    if raw.startswith("\\\\") or raw.startswith("//"):
        raise HarnessVersionProbeError(
            "invalid_executable", f"executable={raw!r} is not a local path"
        )
    if path.suffix.lower() in _REJECTED_SUFFIXES or path.name.lower() in (
        _REJECTED_NAMES
    ):
        raise HarnessVersionProbeError(
            "invalid_executable",
            f"executable={raw!r} is a windows shell or batch template",
        )
    try:
        is_file = path.is_file()
    except OSError as exc:
        raise HarnessVersionProbeError(
            "invalid_executable",
            f"executable={raw!r} error={type(exc).__name__}",
        ) from exc
    if not is_file:
        raise HarnessVersionProbeError(
            "invalid_executable", f"executable={raw!r} is not a file"
        )
    return path


def _validated_timeout(timeout_seconds: object) -> float:
    """Return a finite, positive timeout; bools are not numbers here."""

    if isinstance(timeout_seconds, bool) or not isinstance(
        timeout_seconds, (int, float)
    ):
        raise HarnessVersionProbeError(
            "invalid_timeout", f"timeout_seconds={timeout_seconds!r}"
        )
    timeout = float(timeout_seconds)
    if not math.isfinite(timeout) or timeout <= 0:
        raise HarnessVersionProbeError(
            "invalid_timeout", f"timeout_seconds={timeout_seconds!r}"
        )
    return timeout


def _single_line(stdout: object, canonical: str) -> str:
    """Require one non-empty text line; multiline output is ambiguous.

    The external text is never copied into an error, so a chatty or hostile
    program cannot inject its whole stdout into this module's diagnostics.
    """

    if not isinstance(stdout, str):
        raise HarnessVersionProbeError(
            "unparsable_output",
            f"host={canonical!r} output is not text",
        )
    line = stdout.strip()
    if not line or "\n" in line or "\r" in line:
        raise HarnessVersionProbeError(
            "unparsable_output",
            f"host={canonical!r} output is not one line",
        )
    return line


def _claude_display_version(locked: str) -> str | None:
    """Derive the documented Claude display form from its one locked build.

    The native CLI omits the trailing zero revision of the Windows PE
    ProductVersion stored in the lock.  No other display shape is accepted.
    """

    base, dot, revision = locked.rpartition(".")
    if not dot or not base or revision != _CLAUDE_TRAILING_REVISION:
        return None
    return f"{base}{_CLAUDE_DISPLAY_SUFFIX}"


def _accepted_outputs(canonical: str) -> dict[str, str]:
    """Map every accepted output line to its locked build.

    The values come only from the single ``harness_identity`` table.
    """

    locked = LOCKED_HARNESS_VERSIONS[canonical]
    if canonical == "claude":
        pairs = (
            (_claude_display_version(version), version) for version in locked
        )
    elif canonical == "codex":
        pairs = (
            (f"{_CODEX_NATIVE_PREFIX}{version}", version) for version in locked
        )
    elif canonical == "opencode":
        pairs = (
            item
            for version in locked
            for item in (
                (f"{_OPENCODE_NATIVE_PREFIX}{version}", version),
                (version, version),
            )
        )
    else:
        pairs = ((version, version) for version in locked)
    return {
        output: version for output, version in pairs if output is not None
    }


def _accepted_version(canonical: str, line: str) -> str | None:
    return _accepted_outputs(canonical).get(line)


def _execute_version_probe(
    canonical: str,
    argv: list[str],
    *,
    cwd: Path,
    evidence_executable: str,
    timeout: float,
) -> HarnessVersionEvidence:
    try:
        completed = subprocess.run(
            argv,
            shell=False,
            cwd=str(cwd),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise HarnessVersionProbeError(
            "probe_timeout",
            f"host={canonical!r} timeout={timeout!r}",
        ) from exc
    except OSError as exc:
        raise HarnessVersionProbeError(
            "probe_unavailable",
            f"host={canonical!r} error={type(exc).__name__}",
        ) from exc

    if completed.returncode != 0:
        raise HarnessVersionProbeError(
            "probe_exit_code",
            f"host={canonical!r} returncode={completed.returncode!r}",
        )

    line = _single_line(completed.stdout, canonical)
    version = _accepted_version(canonical, line)
    if version is None:
        raise HarnessVersionProbeError(
            "unparsable_output",
            f"host={canonical!r} output_length={len(line)}",
        )

    return HarnessVersionEvidence(
        host=canonical,
        version=version,
        executable=evidence_executable,
    )


def probe_harness_version(
    host: str,
    executable: str | Path,
    *,
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
) -> HarnessVersionEvidence:
    """Read one locked build from one launcher-selected absolute executable.

    ``host`` is the canonical harness name (the confirmed ``claude_code``
    alias is normalised to ``claude``).  ``executable`` must be an absolute
    local file; it is never resolved through ``PATH``, installed or retried.
    A timeout, non-zero exit, non-text stdout or any output shape without an
    authoritative mapping raises :class:`HarnessVersionProbeError` instead of
    guessing a version.
    """

    canonical = canonical_harness_name(host)
    if canonical is None:
        raise HarnessVersionProbeError("invalid_host", f"host={host!r}")
    path = _validated_executable(executable)
    timeout = _validated_timeout(timeout_seconds)
    executable_text = str(path)
    return _execute_version_probe(
        canonical,
        [executable_text, _VERSION_ARGUMENT],
        cwd=path.parent,
        evidence_executable=executable_text,
        timeout=timeout,
    )


def probe_dsh_node_version(
    node_executable: str | Path,
    entry_script: str | Path,
    *,
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
) -> HarnessVersionEvidence:
    """Read the locked DSH build via ``[node_abs, bin_js_abs, '--version']``."""

    node_path = _validated_executable(node_executable)
    script_path = _validated_executable(entry_script)
    timeout = _validated_timeout(timeout_seconds)
    script_text = str(script_path)
    return _execute_version_probe(
        "dsh",
        [str(node_path), script_text, _VERSION_ARGUMENT],
        cwd=script_path.parent,
        evidence_executable=script_text,
        timeout=timeout,
    )
