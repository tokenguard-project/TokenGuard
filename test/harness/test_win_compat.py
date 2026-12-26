"""Tests for Windows compatibility helpers in the TokenGuard user plugin."""

from __future__ import annotations

import json
import multiprocessing.connection
import shutil
import subprocess
import sys
import time
import uuid
from pathlib import Path

import pytest

from src.harness.user_plugin.win_compat import (
    format_windows_hook_command,
    probe_windows_named_pipe,
    windows_daemon_creationflags,
)

PIPE_PROBE_KEYS = {
    "reachable",
    "pipe_address",
    "latency_ms",
    "platform",
    "error",
    "error_code",
}


class TestWindowsDaemonCreationFlags:
    @pytest.mark.skipif(sys.platform != "win32", reason="Windows only")
    def test_windows_flags(self) -> None:
        flags = windows_daemon_creationflags()
        assert flags == (
            subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP
        )
        assert flags != 0
        assert (flags & subprocess.DETACHED_PROCESS) == 0

    def test_posix_returns_zero(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(sys, "platform", "linux")
        assert windows_daemon_creationflags() == 0


class TestFormatWindowsHookCommand:
    def test_cmd_quotes_paths_with_spaces_and_normalizes_slashes(self) -> None:
        cmd = format_windows_hook_command(
            "C:/Program Files/Python313/python.exe",
            "C:/My Scripts/hook client.py",
            ("--state-dir", "C:/Users/Robin Test/.tokenguard"),
            shell="cmd",
        )
        assert not cmd.startswith("&")
        assert "& " not in cmd
        assert r"C:\Program Files\Python313\python.exe" in cmd
        assert r"C:\My Scripts\hook client.py" in cmd
        assert r'C:\Users\Robin Test\.tokenguard' in cmd
        assert r'"C:\Program Files\Python313\python.exe"' in cmd
        assert r'"C:\My Scripts\hook client.py"' in cmd
        assert r'"C:\Users\Robin Test\.tokenguard"' in cmd

    def test_cmd_escapes_trailing_backslash_in_quoted_path(self) -> None:
        cmd = format_windows_hook_command(
            "C:/Python/python.exe",
            "C:/Scripts/hook.py",
            ("C:/Users/Robin Test/",),
            shell="cmd",
        )
        assert r'C:\Users\Robin Test\\"' in cmd

    def test_cmd_preserves_url_argument(self) -> None:
        cmd = format_windows_hook_command(
            "C:/Python/python.exe",
            "C:/Scripts/hook.py",
            ("https://api.deepseek.com",),
            shell="cmd",
        )
        assert "https://api.deepseek.com" in cmd
        assert "https:\\\\api.deepseek.com" not in cmd

    def test_cmd_quotes_empty_string(self) -> None:
        cmd = format_windows_hook_command(
            "C:/Python/python.exe",
            "C:/Scripts/hook.py",
            ("",),
            shell="cmd",
        )
        assert cmd.endswith('""')
        assert ' ""' in cmd

    def test_cmd_quotes_special_characters(self) -> None:
        cmd = format_windows_hook_command(
            "C:/Python/python.exe",
            "C:/Scripts/hook.py",
            ("a&b", "foo(1)", 'x"y'),
            shell="cmd",
        )
        assert '"a&b"' in cmd
        assert '"foo(1)"' in cmd
        assert r'"x\"y"' in cmd

    @pytest.mark.parametrize("shell", ["powershell", "pwsh"])
    def test_powershell_uses_call_operator_and_single_quotes(
        self, shell: str
    ) -> None:
        cmd = format_windows_hook_command(
            "C:/Program Files/Python313/python.exe",
            "C:/My Scripts/hook client.py",
            ("$HOME", "O'Brien"),
            shell=shell,
        )
        assert cmd.startswith("& ")
        assert r"'C:\Program Files\Python313\python.exe'" in cmd
        assert r"'C:\My Scripts\hook client.py'" in cmd
        assert "'$HOME'" in cmd
        assert "'O''Brien'" in cmd

    @pytest.mark.parametrize("shell", ["bash", "", "sh"])
    def test_invalid_shell_raises(self, shell: str) -> None:
        with pytest.raises(ValueError):
            format_windows_hook_command(
                "C:/Python/python.exe",
                "C:/Scripts/hook.py",
                shell=shell,
            )

    def test_invalid_args_string_raises(self) -> None:
        with pytest.raises(ValueError):
            format_windows_hook_command(
                "C:/Python/python.exe",
                "C:/Scripts/hook.py",
                "--flag",  # type: ignore[arg-type]
                shell="cmd",
            )

    def test_invalid_arg_item_raises(self) -> None:
        with pytest.raises(ValueError):
            format_windows_hook_command(
                "C:/Python/python.exe",
                "C:/Scripts/hook.py",
                (123,),  # type: ignore[arg-type]
                shell="cmd",
            )

    def test_invalid_path_inputs_raise(self) -> None:
        with pytest.raises(ValueError):
            format_windows_hook_command("", "C:/Scripts/hook.py")
        with pytest.raises(ValueError):
            format_windows_hook_command("C:/Python/python.exe", "   ")

    def test_accepts_path_objects(self) -> None:
        cmd = format_windows_hook_command(
            Path("C:/Python/python.exe"),
            Path("C:/Scripts/hook client.py"),
            (Path("C:/Users/Robin Test/state"),),
            shell="cmd",
        )
        assert r"C:\Python\python.exe" in cmd
        assert r'"C:\Scripts\hook client.py"' in cmd
        assert r'"C:\Users\Robin Test\state"' in cmd

    @pytest.mark.skipif(sys.platform != "win32", reason="Windows only")
    def test_cmd_execution_preserves_argv(self, tmp_path: Path) -> None:
        work_dir = tmp_path / "dir with space (1)"
        work_dir.mkdir()
        script = work_dir / "hook client.py"
        script.write_text(
            "import json, sys\nprint(json.dumps(sys.argv[1:]))\n",
            encoding="utf-8",
        )
        state_dir = work_dir / "state dir"
        cmd = format_windows_hook_command(
            sys.executable,
            script,
            [
                "--state-dir",
                str(state_dir),
                "--tag",
                "a&b (1)",
                "--empty",
                "",
            ],
            shell="cmd",
        )
        # Passing ["cmd.exe", "/c", cmd] makes Python's list2cmdline escape
        # embedded quotes as \" which cmd.exe does not interpret; using
        # cmd.exe /d /s /c "<cmd>" passes the exact raw command string.
        proc = subprocess.run(
            f'cmd.exe /d /s /c "{cmd}"',
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr
        assert json.loads(proc.stdout) == [
            "--state-dir",
            str(state_dir),
            "--tag",
            "a&b (1)",
            "--empty",
            "",
        ]

    @pytest.mark.skipif(sys.platform != "win32", reason="Windows only")
    def test_pwsh_execution_preserves_argv(self, tmp_path: Path) -> None:
        pwsh = shutil.which("pwsh")
        if not pwsh:
            pytest.skip("pwsh not available")
        work_dir = tmp_path / "dir with space (1)"
        work_dir.mkdir()
        script = work_dir / "hook client.py"
        script.write_text(
            "import json, sys\nprint(json.dumps(sys.argv[1:]))\n",
            encoding="utf-8",
        )
        state_dir = work_dir / "state dir"
        cmd = format_windows_hook_command(
            sys.executable,
            script,
            [
                "--state-dir",
                str(state_dir),
                "--literal",
                "$env:PATH",
                "--tag",
                "a&b (1)",
            ],
            shell="pwsh",
        )
        proc = subprocess.run(
            [pwsh, "-NoProfile", "-NonInteractive", "-Command", cmd],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr
        assert json.loads(proc.stdout) == [
            "--state-dir",
            str(state_dir),
            "--literal",
            "$env:PATH",
            "--tag",
            "a&b (1)",
        ]


class TestProbeWindowsNamedPipe:
    def test_non_windows(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(sys, "platform", "linux")
        result = probe_windows_named_pipe(r"\\.\pipe\tg-test")
        assert set(result.keys()) == PIPE_PROBE_KEYS
        assert result["reachable"] is False
        assert result["error"] == "not_windows"
        assert result["error_code"] is None
        assert result["platform"] == "linux"
        assert result["pipe_address"] == r"\\.\pipe\tg-test"
        assert result["latency_ms"] == 0.0

    @pytest.mark.parametrize("address", ["", "   ", None])
    def test_invalid_pipe_address(self, address: object) -> None:
        result = probe_windows_named_pipe(address)  # type: ignore[arg-type]
        assert set(result.keys()) == PIPE_PROBE_KEYS
        assert result["reachable"] is False
        assert result["error"] == "invalid_pipe_address"
        assert result["error_code"] is None

    @pytest.mark.parametrize("timeout_s", [-1, -0.001, float("nan"), float("inf")])
    def test_invalid_timeout_raises(self, timeout_s: float) -> None:
        with pytest.raises(ValueError):
            probe_windows_named_pipe(r"\\.\pipe\tg-test", timeout_s=timeout_s)

    @pytest.mark.parametrize("timeout_s", [True, False])
    def test_bool_timeout_raises(self, timeout_s: bool) -> None:
        with pytest.raises(ValueError):
            probe_windows_named_pipe(r"\\.\pipe\tg-test", timeout_s=timeout_s)

    @pytest.mark.skipif(sys.platform != "win32", reason="Windows only")
    def test_nonexistent_pipe(self) -> None:
        address = rf"\\.\pipe\tg-nonexistent-{uuid.uuid4().hex}"
        start = time.perf_counter()
        result = probe_windows_named_pipe(address, timeout_s=0.5)
        elapsed = time.perf_counter() - start
        assert set(result.keys()) == PIPE_PROBE_KEYS
        assert result["reachable"] is False
        assert result["error_code"] == 2
        assert result["error"] == "pipe_not_found"
        assert elapsed < 0.5

    @pytest.mark.skipif(sys.platform != "win32", reason="Windows only")
    def test_live_pipe_then_closed(self) -> None:
        address = rf"\\.\pipe\tg-test-{uuid.uuid4().hex}"
        listener = multiprocessing.connection.Listener(
            address, family="AF_PIPE"
        )
        try:
            result = probe_windows_named_pipe(address, timeout_s=1.0)
            assert set(result.keys()) == PIPE_PROBE_KEYS
            assert result["reachable"] is True
            assert result["error"] is None
            assert result["error_code"] is None
            assert result["latency_ms"] >= 0.0
        finally:
            listener.close()
        after = probe_windows_named_pipe(address, timeout_s=1.0)
        assert after["reachable"] is False
        assert after["error_code"] == 2
