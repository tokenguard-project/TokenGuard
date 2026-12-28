"""Syntax, flag-parsing, dry-run, and documentation tests for local installers."""

from __future__ import annotations

import os
import re
import shutil
import stat
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
INSTALL_SH = REPO_ROOT / "install.sh"
INSTALL_PS1 = REPO_ROOT / "install.ps1"
README_MD = REPO_ROOT / "README.md"


def _clean_env(home_dir: Path) -> dict[str, str]:
    env = {
        "PATH": "/usr/bin:/bin",
        "HOME": str(home_dir),
        "CODEX_HOME": str(home_dir / ".codex"),
        "DSH_HOME": str(home_dir / ".dsh"),
    }
    return env


@pytest.mark.skipif(os.name == "nt", reason="POSIX shell syntax test")
def test_install_sh_executable_and_syntax() -> None:
    assert INSTALL_SH.is_file()
    mode = INSTALL_SH.stat().st_mode
    assert mode & stat.S_IXUSR, "install.sh must be executable"

    for shell in ("sh", "bash"):
        shell_bin = shutil.which(shell)
        if shell_bin is None:
            continue
        proc = subprocess.run(
            [shell_bin, "-n", str(INSTALL_SH)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"{shell} -n failed: {proc.stderr}"


@pytest.mark.skipif(os.name == "nt", reason="POSIX shell CLI test")
def test_install_sh_help() -> None:
    proc = subprocess.run(
        ["sh", str(INSTALL_SH), "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    for flag in (
        "--hosts",
        "--trust-codex-hooks",
        "--no-trust-codex-hooks",
        "--python",
        "--state-dir",
        "--uninstall",
        "--dry-run",
    ):
        assert flag in proc.stdout


@pytest.mark.skipif(os.name == "nt", reason="POSIX shell dry-run test")
def test_install_sh_dry_run_defaults_and_autodetect(tmp_path: Path) -> None:
    # 1. Clean HOME with no host directories -> falls back cleanly to all 3 hosts
    #    (or detects Codex.app on macOS if /Applications/Codex.app exists).
    empty_home = tmp_path / "empty_home"
    empty_home.mkdir()
    state_dir = tmp_path / "state_should_not_be_created"
    env = _clean_env(empty_home)

    proc = subprocess.run(
        [
            "sh",
            str(INSTALL_SH),
            "--dry-run",
            "--state-dir",
            str(state_dir),
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"
    assert not state_dir.exists(), "--dry-run must not create state_dir"
    assert "-m pip install -e " in proc.stdout
    assert "--no-build-isolation" in proc.stdout
    assert "-m src.harness.user_plugin.cli install " in proc.stdout
    assert "--start" in proc.stdout
    assert "--trust-codex-hooks" in proc.stdout
    assert "-m src.harness.user_plugin.cli doctor" in proc.stdout
    assert "tokenguard savings --watch" in proc.stdout
    assert "tokenguard status --pill" in proc.stdout
    assert "tokenguard set-mode off" in proc.stdout

    # 2. Explicit --hosts claude omits --trust-codex-hooks.
    proc_claude = subprocess.run(
        [
            "sh",
            str(INSTALL_SH),
            "--dry-run",
            "--hosts",
            "claude",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_claude.returncode == 0, proc_claude.stderr
    assert "--hosts claude " in proc_claude.stdout
    assert "--trust-codex-hooks" not in proc_claude.stdout


@pytest.mark.skipif(os.name == "nt", reason="POSIX shell dry-run test")
def test_install_sh_dry_run_flags_and_opt_out(tmp_path: Path) -> None:
    home = tmp_path / "home"
    home.mkdir()
    state_dir = tmp_path / "custom_state"
    fake_py = "/opt/custom/bin/python3.12"

    proc = subprocess.run(
        [
            "bash",
            str(INSTALL_SH),
            "--hosts",
            "claude,codex",
            "--no-trust-codex-hooks",
            "--python",
            fake_py,
            "--state-dir",
            str(state_dir),
            "--dry-run",
        ],
        env=_clean_env(home),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"
    assert f"[dry-run] {fake_py} -m pip install -e " in proc.stdout
    assert "--hosts claude,codex" in proc.stdout
    assert f"--python-exe {fake_py}" in proc.stdout
    assert f"--state-dir {state_dir}" in proc.stdout
    assert "--trust-codex-hooks" not in proc.stdout
    assert f"doctor --state-dir {state_dir}" in proc.stdout
    assert f'./install.sh --uninstall --state-dir "{state_dir}"' in proc.stdout
    assert not state_dir.exists()

    # `--hosts all` expands to all three hosts.
    proc_all = subprocess.run(
        ["sh", str(INSTALL_SH), "--hosts=all", "--dry-run"],
        env=_clean_env(home),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_all.returncode == 0, proc_all.stderr
    assert "--hosts claude,codex,dsh" in proc_all.stdout


@pytest.mark.skipif(os.name == "nt", reason="POSIX shell dry-run test")
def test_install_sh_dry_run_uninstall(tmp_path: Path) -> None:
    home = tmp_path / "home"
    home.mkdir()
    state_dir = tmp_path / "state"

    proc = subprocess.run(
        [
            "sh",
            str(INSTALL_SH),
            "--uninstall",
            "--state-dir",
            str(state_dir),
            "--dry-run",
        ],
        env=_clean_env(home),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"
    assert f"stop --state-dir {state_dir}" in proc.stdout
    assert f"uninstall --hosts claude,codex,dsh --state-dir {state_dir}" in proc.stdout
    assert "pip install" not in proc.stdout
    assert "doctor" not in proc.stdout


@pytest.mark.skipif(os.name == "nt", reason="POSIX shell validation test")
def test_install_sh_rejects_unknown_flag_and_invalid_host(tmp_path: Path) -> None:
    env = _clean_env(tmp_path)

    bad_flag = subprocess.run(
        ["sh", str(INSTALL_SH), "--does-not-exist"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad_flag.returncode == 2
    assert "Unknown option" in bad_flag.stderr

    bad_host = subprocess.run(
        ["sh", str(INSTALL_SH), "--hosts", "claude,unknown", "--dry-run"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad_host.returncode == 2
    assert "Unsupported host" in bad_host.stderr


def test_install_ps1_structure_and_flag_parity() -> None:
    assert INSTALL_PS1.is_file()
    text = INSTALL_PS1.read_text(encoding="utf-8")

    # Balanced braces sanity check.
    assert text.count("{") == text.count("}"), "Unbalanced braces in install.ps1"

    for required in (
        "Set-StrictMode",
        "--hosts",
        "--trust-codex-hooks",
        "--no-trust-codex-hooks",
        "--python",
        "--state-dir",
        "--uninstall",
        "--dry-run",
        "--no-build-isolation",
        "requirements.txt",
        "src.harness.user_plugin.cli",
        "tokenguard savings --watch",
        "tokenguard status --pill",
        "tokenguard set-mode off",
    ):
        assert required in text, f"Missing {required!r} in install.ps1"

    # Never embed raw API keys in install scripts.
    assert not re.search(r"sk-[A-Za-z0-9]{16,}", text)
    assert not re.search(r"sk-[A-Za-z0-9]{16,}", INSTALL_SH.read_text(encoding="utf-8"))

    pwsh = shutil.which("pwsh")
    if pwsh is not None:
        proc = subprocess.run(
            [pwsh, "-NoProfile", "-File", str(INSTALL_PS1), "--dry-run"],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"pwsh --dry-run failed: {proc.stderr}"
        assert "[dry-run]" in proc.stdout


def test_readme_hygiene_and_required_sections() -> None:
    readme_zh = REPO_ROOT / "README_ZH.md"
    per_doc_desktop = {
        README_MD: "Codex Desktop",
        readme_zh: "Codex 桌面端",
    }
    for doc_path, desktop_label in per_doc_desktop.items():
        assert doc_path.is_file(), f"Missing {doc_path.name}"
        text = doc_path.read_text(encoding="utf-8")

        # Never echo raw API keys in README files.
        assert not re.search(r"sk-[A-Za-z0-9]{16,}", text)

        for required in (
            "./install.sh",
            ".\\install.ps1",
            "--trust-codex-hooks",
            desktop_label,
            "tokenguard savings --watch",
            "tail -f ~/.tokenguard/savings.log",
            "tokenguard status --pill",
            "tokenguard report --session",
            "./install.sh --uninstall",
            "EVALUATION.md",
            "assets/wechat-group-qr.jpg",
        ):
            assert required in text, f"Missing {required!r} in {doc_path.name}"
