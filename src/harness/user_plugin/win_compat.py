"""Windows compatibility helpers for the TokenGuard user plugin.

Pure Python standard library only so the module imports cleanly on POSIX and
under ``python -S -I``. Platform checks use ``sys.platform`` explicitly so
tests can monkeypatch it.
"""

from __future__ import annotations

import ctypes
import math
import re
import subprocess
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

__all__ = [
    "windows_daemon_creationflags",
    "format_windows_hook_command",
    "probe_windows_named_pipe",
]

ERROR_FILE_NOT_FOUND = 2
ERROR_ACCESS_DENIED = 5
ERROR_INVALID_NAME = 123
ERROR_SEM_TIMEOUT = 121
ERROR_PIPE_BUSY = 231

_FALLBACK_CREATE_NO_WINDOW = 0x08000000
_FALLBACK_CREATE_NEW_PROCESS_GROUP = 0x00000200
_MAX_WAIT_TIMEOUT_MS = 0xFFFFFFFE

_ERROR_NAMES: dict[int, str] = {
    ERROR_FILE_NOT_FOUND: "pipe_not_found",
    ERROR_ACCESS_DENIED: "access_denied",
    ERROR_SEM_TIMEOUT: "timeout",
    ERROR_INVALID_NAME: "invalid_pipe_name",
    ERROR_PIPE_BUSY: "pipe_busy",
}

_CMD_NEEDS_QUOTING_RE = re.compile(r'[\s"&|<>^()!%;,=]')
_WINDOWS_DRIVE_RE = re.compile(r"^[A-Za-z]:[\\/]")
_PS_SAFE_TOKEN_RE = re.compile(r"^[A-Za-z0-9._:\\/-]+$")
_VALID_SHELLS = ("cmd", "powershell", "pwsh")


def windows_daemon_creationflags() -> int:
    """Return subprocess creation flags for a Windows daemon process."""
    if sys.platform != "win32":
        return 0
    return int(
        getattr(subprocess, "CREATE_NO_WINDOW", _FALLBACK_CREATE_NO_WINDOW)
        | getattr(
            subprocess,
            "CREATE_NEW_PROCESS_GROUP",
            _FALLBACK_CREATE_NEW_PROCESS_GROUP,
        )
    )


def _quote_cmd_arg(token: str) -> str:
    if token == "":
        return '""'
    if not _CMD_NEEDS_QUOTING_RE.search(token) and not any(
        ch in token for ch in "\t\n\r"
    ):
        return token
    out: list[str] = ['"']
    backslashes = 0
    for ch in token:
        if ch == "\\":
            backslashes += 1
        elif ch == '"':
            out.append("\\" * (2 * backslashes + 1))
            out.append('"')
            backslashes = 0
        else:
            if backslashes:
                out.append("\\" * backslashes)
                backslashes = 0
            out.append(ch)
    if backslashes:
        out.append("\\" * (2 * backslashes))
    out.append('"')
    return "".join(out)


def _quote_ps_arg(token: str) -> str:
    if token == "":
        return "''"
    if _PS_SAFE_TOKEN_RE.match(token):
        return token
    return "'" + token.replace("'", "''") + "'"


def _normalize_arg(item: str | Path, *, is_path: bool) -> str:
    text = str(item)
    if is_path:
        return text.replace("/", "\\")
    if (
        _WINDOWS_DRIVE_RE.match(text)
        or text.startswith("\\\\")
        or text.startswith("//")
    ):
        return text.replace("/", "\\")
    return text


def format_windows_hook_command(
    python_exe: str | Path,
    script_path: str | Path,
    args: Sequence[str] = (),
    *,
    shell: str = "cmd",
) -> str:
    """Format a hook command line suitable for the given Windows shell."""
    if not isinstance(shell, str):
        raise ValueError(f"Unsupported shell: {shell!r}")
    normalized_shell = shell.strip().lower()
    if normalized_shell not in _VALID_SHELLS:
        raise ValueError(f"Unsupported shell: {shell!r}")

    if not isinstance(python_exe, (str, Path)) or not str(python_exe).strip():
        raise ValueError("python_exe must be a non-empty str or Path")
    if not isinstance(script_path, (str, Path)) or not str(script_path).strip():
        raise ValueError("script_path must be a non-empty str or Path")

    if isinstance(args, (str, bytes)) or not isinstance(args, Sequence):
        raise ValueError("args must be a sequence of strings")
    normalized_args: list[str] = []
    for item in args:
        if not isinstance(item, (str, Path)):
            raise ValueError("args must be a sequence of strings")
        normalized_args.append(_normalize_arg(item, is_path=isinstance(item, Path)))

    tokens = [
        _normalize_arg(python_exe, is_path=True),
        _normalize_arg(script_path, is_path=True),
        *normalized_args,
    ]

    if normalized_shell == "cmd":
        return " ".join(_quote_cmd_arg(tok) for tok in tokens)
    return "& " + " ".join(_quote_ps_arg(tok) for tok in tokens)


def _win32_error_name(code: int) -> str:
    return _ERROR_NAMES.get(code, f"winerror_{code}")


def _pipe_probe_result(
    *,
    reachable: bool,
    pipe_address: str,
    latency_ms: float,
    error: str | None,
    error_code: int | None,
) -> dict[str, Any]:
    return {
        "reachable": reachable,
        "pipe_address": pipe_address,
        "latency_ms": latency_ms,
        "platform": sys.platform,
        "error": error,
        "error_code": error_code,
    }


def probe_windows_named_pipe(
    pipe_address: str, timeout_s: float = 1.5
) -> dict[str, Any]:
    """Probe a Windows named pipe with ``WaitNamedPipeW`` without opening it."""
    if (
        isinstance(timeout_s, bool)
        or not isinstance(timeout_s, (int, float))
        or not math.isfinite(timeout_s)
        or timeout_s < 0
    ):
        raise ValueError("timeout_s must be a non-negative finite number")

    timeout_ms = max(
        1,
        min(_MAX_WAIT_TIMEOUT_MS, int(math.ceil(timeout_s * 1000.0))),
    )

    if not isinstance(pipe_address, str) or not pipe_address.strip():
        return _pipe_probe_result(
            reachable=False,
            pipe_address=str(pipe_address),
            latency_ms=0.0,
            error="invalid_pipe_address",
            error_code=None,
        )

    if sys.platform != "win32":
        return _pipe_probe_result(
            reachable=False,
            pipe_address=pipe_address,
            latency_ms=0.0,
            error="not_windows",
            error_code=None,
        )

    from ctypes import wintypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    wait_named_pipe = kernel32.WaitNamedPipeW
    wait_named_pipe.argtypes = [wintypes.LPCWSTR, wintypes.DWORD]
    wait_named_pipe.restype = wintypes.BOOL

    ctypes.set_last_error(0)
    start = time.perf_counter()
    ok = bool(wait_named_pipe(pipe_address, timeout_ms))
    latency_ms = round((time.perf_counter() - start) * 1000.0, 3)

    if ok:
        return _pipe_probe_result(
            reachable=True,
            pipe_address=pipe_address,
            latency_ms=latency_ms,
            error=None,
            error_code=None,
        )

    code = int(ctypes.get_last_error())
    return _pipe_probe_result(
        reachable=False,
        pipe_address=pipe_address,
        latency_ms=latency_ms,
        error=_win32_error_name(code),
        error_code=code,
    )
