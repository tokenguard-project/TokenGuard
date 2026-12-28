"""Run a native judge CLI in a disposable working directory."""

from __future__ import annotations

import contextlib
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from threading import Event, Thread
from uuid import uuid4

from .judge_contracts import CancellationToken, build_judge_bypass_env
from .win_compat import windows_daemon_creationflags

__all__ = [
    "IsolatedProcessResult",
    "resolve_cli_executable",
    "build_isolated_env",
    "run_isolated_cli",
]

_WINDOWS = sys.platform == "win32"
_WINDOWS_CLI_SUFFIXES = (".exe", ".cmd", ".bat", ".ps1")
_CREATE_SUSPENDED = 0x00000004
_BATCH_METACHARS = frozenset('%!^&|<>\r\n\0')
_OS_ENV = frozenset({
    "PATH", "SYSTEMROOT", "WINDIR", "SYSTEMDRIVE", "COMSPEC", "PATHEXT",
    "USERPROFILE", "HOMEDRIVE", "HOMEPATH", "HOME", "APPDATA", "LOCALAPPDATA",
    "TEMP", "TMP", "TMPDIR", "LANG", "LANGUAGE",
    "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY",
    "SSL_CERT_FILE", "SSL_CERT_DIR", "REQUESTS_CA_BUNDLE", "NODE_EXTRA_CA_CERTS",
    "CLAUDE_CONFIG_DIR", "CODEX_HOME", "DSH_HOME", "GEMINI_CONFIG_DIR",
})


@dataclass(frozen=True)
class IsolatedProcessResult:
    exit_code: int
    stdout: str
    stderr: str
    timed_out: bool
    cancelled: bool
    latency_ms: int
    run_id: str
    error: str | None = None


def resolve_cli_executable(
    candidates: Sequence[str], environ: Mapping[str, str] | None = None
) -> Path | None:
    """Resolve a CLI on the supplied PATH, preferring Windows executables."""
    env = os.environ if environ is None else environ
    if not _WINDOWS:
        for candidate in candidates:
            if not candidate:
                continue
            found = shutil.which(candidate, path=env.get("PATH", os.defpath))
            if found:
                # Keep shim symlinks intact since some launchers use their own path.
                return Path(found).absolute()
        return None

    env = {name.upper(): value for name, value in env.items()}
    directories = [
        Path(part.strip('"')).absolute()
        for part in env.get("PATH", os.defpath).split(os.pathsep)
        if part.strip('"')
    ]
    for extension in _WINDOWS_CLI_SUFFIXES:
        for candidate in filter(None, candidates):
            path = Path(candidate)
            if path.suffix and path.suffix.lower() != extension:
                continue
            name = candidate if path.suffix else candidate + extension
            choices = (
                (Path(name).absolute(),)
                if path.parent != Path(".") or path.drive
                else (directory / name for directory in directories)
            )
            for choice in choices:
                if (found := shutil.which(str(choice))) and Path(found).suffix.lower() == extension:
                    return Path(found)
    return None


def build_isolated_env(
    base_env: Mapping[str, str] | None,
    *,
    run_id: str,
    extra_env: Mapping[str, str] | None = None,
    depth: int = 1,
) -> dict[str, str]:
    """Inherit OS plumbing and apply caller-scoped settings before the bypass."""
    base = os.environ if base_env is None else base_env
    isolated = {
        name: value for name, value in base.items()
        if name.upper() in _OS_ENV or name.upper().startswith(("XDG_", "LC_"))
    }
    if _WINDOWS:
        isolated = {name.upper(): value for name, value in isolated.items()}
        isolated.update({name.upper(): value for name, value in (extra_env or {}).items()})
    else:
        isolated.update(extra_env or {})
    isolated.update(build_judge_bypass_env(run_id, depth=depth))
    return isolated


def _system_program(name: str) -> str:
    return str(Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / name)


def _windows_options() -> dict:
    startup = subprocess.STARTUPINFO()
    startup.dwFlags |= subprocess.STARTF_USESHOWWINDOW
    startup.wShowWindow = subprocess.SW_HIDE
    return {"creationflags": windows_daemon_creationflags(), "startupinfo": startup}


def _windows_command(argv: Sequence[str]) -> tuple[Sequence[str] | str, str | None]:
    suffix = Path(argv[0]).suffix.lower()
    if suffix == ".ps1":
        powershell = _system_program(r"WindowsPowerShell\v1.0\powershell.exe")
        return [powershell, "-NoProfile", "-NonInteractive", "-File", *argv], powershell
    if suffix not in (".cmd", ".bat"):
        return argv, None

    # Batch shims commonly forward %*. Restrict characters that can be
    # interpreted again by cmd even when the first expansion is quoted.
    if (
        any(_BATCH_METACHARS.intersection(arg) for arg in argv)
        or any("(" in arg or ")" in arg for arg in argv[1:])
        or '"' in argv[0]
    ):
        raise ValueError("unsupported_batch_argument")
    cmd = _system_program("cmd.exe")
    arguments = subprocess.list2cmdline(argv[1:])
    return f'{subprocess.list2cmdline([cmd])} /d /v:off /s /c ""{argv[0]}" {arguments}"', cmd


class _WindowsJob:
    """Assign a suspended process to a job before allowing it to spawn."""

    def __init__(self, proc: subprocess.Popen[bytes]) -> None:
        import ctypes
        from ctypes import wintypes

        self._kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        self._kernel.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
        self._kernel.CreateJobObjectW.restype = wintypes.HANDLE
        self._kernel.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
        self._kernel.TerminateJobObject.argtypes = [wintypes.HANDLE, wintypes.UINT]
        self._kernel.CloseHandle.argtypes = [wintypes.HANDLE]
        self._handle = self._kernel.CreateJobObjectW(None, None)
        if self._handle and not self._kernel.AssignProcessToJobObject(self._handle, proc._handle):
            # A parent job can prohibit nesting. Use taskkill in that case.
            self._kernel.CloseHandle(self._handle)
            self._handle = None

    @staticmethod
    def resume(proc: subprocess.Popen[bytes]) -> None:
        import ctypes
        from ctypes import wintypes

        resume = ctypes.WinDLL("ntdll").NtResumeProcess
        resume.argtypes = [wintypes.HANDLE]
        resume.restype = wintypes.LONG
        if resume(proc._handle) < 0:
            raise OSError("process_resume_failed")

    def terminate(self) -> bool:
        if not self._handle:
            return False
        try:
            return bool(self._kernel.TerminateJobObject(self._handle, 1))
        finally:
            self._kernel.CloseHandle(self._handle)
            self._handle = None


def _terminate_tree(proc: subprocess.Popen[bytes], job: _WindowsJob | None) -> None:
    if _WINDOWS:
        if job is not None and job.terminate():
            return
        if proc.poll() is None:
            with contextlib.suppress(OSError, subprocess.TimeoutExpired):
                subprocess.run(
                    [_system_program("taskkill.exe"), "/T", "/F", "/PID", str(proc.pid)],
                    stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL, timeout=1, **_windows_options(),
                )
    else:
        with contextlib.suppress(OSError):
            os.killpg(proc.pid, signal.SIGKILL)
    with contextlib.suppress(OSError):
        proc.kill()


def run_isolated_cli(
    argv: Sequence[str],
    *,
    stdin_text: str,
    timeout_s: float,
    environ: Mapping[str, str] | None = None,
    cancel: CancellationToken | None = None,
    extra_env: Mapping[str, str] | None = None,
    run_id: str | None = None,
) -> IsolatedProcessResult:
    """Capture UTF-8 output and enforce timeout or cancellation during pipe I/O."""
    started = time.monotonic()
    deadline = started + timeout_s
    run_id = run_id or uuid4().hex
    proc = None
    job = None
    timed_out = cancelled = False
    stdout = stderr = b""
    error = None
    done = Event()

    def communicate(process: subprocess.Popen[bytes]) -> None:
        nonlocal stdout, stderr, error
        try:
            stdout, stderr = process.communicate(stdin_text.encode("utf-8"))
        except (OSError, ValueError) as exc:
            error = type(exc).__name__
        finally:
            done.set()

    try:
        cancelled = cancel is not None and cancel.is_cancelled
        timed_out = not cancelled and timeout_s <= 0
        if not cancelled and not timed_out:
            if not argv:
                raise FileNotFoundError
            executable = resolve_cli_executable((argv[0],), environ)
            if executable is None:
                raise FileNotFoundError
            command: Sequence[str] | str = [str(executable), *argv[1:]]
            application = None
            options = {"start_new_session": True}
            if _WINDOWS:
                command, application = _windows_command(command)
                options = _windows_options()
                options["creationflags"] |= _CREATE_SUSPENDED
            env = build_isolated_env(environ, run_id=run_id, extra_env=extra_env)
            with tempfile.TemporaryDirectory(prefix="tg_judge_") as cwd:
                proc = subprocess.Popen(
                    command, executable=application, cwd=cwd, env=env, shell=False,
                    stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                    **options,
                )
                try:
                    if _WINDOWS:
                        job = _WindowsJob(proc)
                        job.resume(proc)
                    Thread(target=communicate, args=(proc,), daemon=True).start()
                    while not done.is_set():
                        cancelled = cancel is not None and cancel.is_cancelled
                        remaining = deadline - time.monotonic()
                        timed_out = not cancelled and remaining <= 0
                        if cancelled or timed_out:
                            break
                        done.wait(min(remaining, 0.05))
                finally:
                    _terminate_tree(proc, job)
                    if not done.wait(1):
                        error = "pipe_cleanup_timeout"
                    proc.wait(timeout=1)
    except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
        error = error or type(exc).__name__

    return IsolatedProcessResult(
        exit_code=proc.returncode if proc is not None and proc.returncode is not None else -1,
        stdout=stdout.decode("utf-8", errors="replace"),
        stderr=stderr.decode("utf-8", errors="replace"),
        timed_out=timed_out,
        cancelled=cancelled,
        latency_ms=round((time.monotonic() - started) * 1000),
        run_id=run_id,
        error=error,
    )
