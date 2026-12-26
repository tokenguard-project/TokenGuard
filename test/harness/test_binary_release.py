"""Unit and integration tests for sourceless binary release support."""

from __future__ import annotations

import importlib.util
import os
import shutil
import subprocess
import sys
import types
from pathlib import Path
from typing import Any

import pytest
import yaml

from src.harness.user_plugin import binary_entry, cli, config, installer

REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_fake_binary_bundle(root: Path, *, exe_name: str = "tokenguard") -> Path:
    bin_dir = root / "bin"
    internal_dir = bin_dir / "_internal"
    internal_dir.mkdir(parents=True)
    exe = bin_dir / exe_name
    exe.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    if os.name != "nt":
        os.chmod(exe, 0o755)
    dsh_dir = root / "dsh-plugin"
    dsh_dir.mkdir(parents=True)
    (dsh_dir / "index.mjs").write_text("export const ok = true;\n", encoding="utf-8")
    return exe


def test_is_frozen_binary_exe_and_defaults(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bundle = tmp_path / "tokenguard-v0.3.0-macos"
    exe = _make_fake_binary_bundle(bundle)

    # Regular binary with sibling _internal/ is detected as frozen binary.
    assert config.is_frozen_binary_exe(exe) is True
    win_bundle = tmp_path / "win_bundle"
    win_exe = _make_fake_binary_bundle(win_bundle, exe_name="tokenguard.exe")
    assert config.is_frozen_binary_exe(win_exe) is True

    # Non-frozen python interpreter or pip console script (no _internal/) is False.
    venv_bin = tmp_path / "venv" / "bin"
    venv_bin.mkdir(parents=True)
    pip_script = venv_bin / "tokenguard"
    pip_script.write_text("#!/usr/bin/env python3\n", encoding="utf-8")
    assert config.is_frozen_binary_exe(pip_script) is False
    assert config.is_frozen_binary_exe(sys.executable) is False
    assert config.is_frozen_binary_exe(None) is False
    assert config.is_frozen_binary_exe("") is False

    # Frozen sys.frozen mode resolves repo_root to bundle root (parent of bin/).
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", str(exe))
    assert Path(config._default_repo_root()) == bundle.resolve(strict=False)
    assert Path(config._default_python_exe()) == exe.resolve(strict=False)
    assert config.is_frozen_binary_exe(exe) is True
    assert Path(config.infer_bundle_root_for_exe(exe) or "") == bundle.resolve(
        strict=False
    )

    # Symlink alias with a custom name (e.g. `tg -> .../bin/tokenguard`) is
    # also recognized after symlink resolution.
    if os.name != "nt":
        monkeypatch.setattr(sys, "frozen", False, raising=False)
        alias = tmp_path / "tg"
        alias.symlink_to(exe)
        assert config.is_frozen_binary_exe(alias) is True
        assert Path(
            config.infer_bundle_root_for_exe(alias) or ""
        ) == bundle.resolve(strict=False)


def test_dsh_plugin_entry_path_source_vs_binary(tmp_path: Path) -> None:
    # Source repo resolves to .ts entrypoint.
    assert installer.dsh_plugin_entry_path(REPO_ROOT) == (
        REPO_ROOT / "src" / "harness" / "dsh_plugin" / "index.ts"
    )

    # Binary bundle without src/ resolves to minified dsh-plugin/index.mjs.
    bundle = tmp_path / "binary_bundle"
    _make_fake_binary_bundle(bundle)
    assert installer.dsh_plugin_entry_path(bundle) == (
        bundle / "dsh-plugin" / "index.mjs"
    )


def test_hook_commands_for_frozen_binary_posix_and_windows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bundle = tmp_path / "my bundle"
    exe = _make_fake_binary_bundle(bundle)
    state_dir = tmp_path / "my state"

    monkeypatch.setattr(installer, "_is_windows", lambda: False)
    claude_cmd = installer.build_claude_hook_command(
        exe, installer.hook_client_path_for(bundle), state_dir
    )
    codex_cmd = installer.build_codex_hook_command(
        exe, installer.hook_client_path_for(bundle), state_dir
    )
    assert "hook_client.py" not in claude_cmd
    assert "_hook --host claude --state-dir" in claude_cmd
    assert f'"{exe.as_posix()}"' in claude_cmd
    assert "hook_client.py" not in codex_cmd
    assert "_hook --host codex --state-dir" in codex_cmd
    assert f'"{exe.as_posix()}"' in codex_cmd

    # Windows cmd vs PowerShell / pwsh formatting (including special chars).
    monkeypatch.setattr(installer, "_is_windows", lambda: True)
    win_cmd = installer.build_codex_hook_command(
        exe, installer.hook_client_path_for(bundle), state_dir, shell="cmd"
    )
    win_ps = installer.build_codex_hook_command(
        exe, installer.hook_client_path_for(bundle), state_dir, shell="powershell"
    )
    win_pwsh = installer.build_codex_hook_command(
        exe, installer.hook_client_path_for(bundle), state_dir, shell="pwsh"
    )
    assert "_hook --host codex --state-dir" in win_cmd
    assert "hook_client.py" not in win_cmd
    assert win_ps.startswith("& ")
    assert "_hook --host codex --state-dir" in win_ps
    assert win_pwsh == win_ps
    assert "'" in win_pwsh  # PowerShell single-quotes paths with spaces


def test_binary_entry_dispatches_all_modes(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    calls: list[tuple[str, Any]] = []

    fake_hook = types.SimpleNamespace(
        main=lambda argv=None: (calls.append(("hook", list(argv or []))), 0)[1]
    )
    fake_daemon = types.SimpleNamespace(
        main=lambda argv=None: (calls.append(("daemon", list(argv or []))), 0)[1]
    )
    fake_dsh = types.SimpleNamespace(
        main=lambda: (calls.append(("dsh", [])), 0)[1]
    )
    fake_cli = types.SimpleNamespace(
        main=lambda argv=None: (calls.append(("cli", list(argv or []))), 0)[1]
    )

    import src.harness as harness_pkg
    import src.harness.user_plugin as user_plugin_pkg

    monkeypatch.setitem(sys.modules, "src.harness.user_plugin.hook_client", fake_hook)
    monkeypatch.setitem(sys.modules, "src.harness.user_plugin.daemon", fake_daemon)
    monkeypatch.setitem(sys.modules, "src.harness.dsh_bridge", fake_dsh)
    monkeypatch.setitem(sys.modules, "src.harness.user_plugin.cli", fake_cli)
    monkeypatch.setattr(user_plugin_pkg, "hook_client", fake_hook, raising=False)
    monkeypatch.setattr(user_plugin_pkg, "daemon", fake_daemon, raising=False)
    monkeypatch.setattr(user_plugin_pkg, "cli", fake_cli, raising=False)
    monkeypatch.setattr(harness_pkg, "dsh_bridge", fake_dsh, raising=False)

    assert binary_entry.main(["_hook", "--host", "claude", "--state-dir", "/tmp/s"]) == 0
    assert binary_entry.main(["_daemon", "--state-dir", "/tmp/s"]) == 0
    assert binary_entry.main(["_dsh-bridge"]) == 0
    assert binary_entry.main(["-B", "-X", "utf8", "-m", "src.harness.dsh_bridge"]) == 0
    assert binary_entry.main(["-B", "-m", "src.harness.user_plugin.daemon", "--state-dir", "/tmp/s"]) == 0
    assert binary_entry.main(["-m", "src.harness.user_plugin.cli", "status", "--json"]) == 0
    assert binary_entry.main(["-S", "-I", "-X", "utf8", "/opt/hook_client.py", "--host", "codex"]) == 0
    assert binary_entry.main(["status", "--pill"]) == 0

    assert calls == [
        ("hook", ["--host", "claude", "--state-dir", "/tmp/s"]),
        ("daemon", ["--state-dir", "/tmp/s"]),
        ("dsh", []),
        ("dsh", []),
        ("daemon", ["--state-dir", "/tmp/s"]),
        ("cli", ["status", "--json"]),
        ("hook", ["--host", "codex"]),
        ("cli", ["status", "--pill"]),
    ]

    rc = binary_entry.main(["-B", "-m", "nonexistent.mod"])
    assert rc == 2
    assert "unsupported module dispatch" in capsys.readouterr().err


def test_binary_entry_wires_certifi_tls_ca_bundle_when_frozen(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_ca = tmp_path / "cacert.pem"
    fake_ca.write_text("-----BEGIN CERTIFICATE-----\n", encoding="utf-8")
    fake_certifi = types.SimpleNamespace(where=lambda: str(fake_ca))

    monkeypatch.setitem(sys.modules, "certifi", fake_certifi)
    monkeypatch.delenv("SSL_CERT_FILE", raising=False)
    monkeypatch.delenv("REQUESTS_CA_BUNDLE", raising=False)

    # Non-frozen process does not touch SSL_CERT_FILE.
    monkeypatch.setattr(sys, "frozen", False, raising=False)
    binary_entry._ensure_tls_ca_bundle()
    assert "SSL_CERT_FILE" not in os.environ

    # Frozen process points SSL_CERT_FILE / REQUESTS_CA_BUNDLE to certifi.
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    binary_entry._ensure_tls_ca_bundle()
    assert os.environ["SSL_CERT_FILE"] == str(fake_ca)
    assert os.environ["REQUESTS_CA_BUNDLE"] == str(fake_ca)

    # Existing valid SSL_CERT_FILE is preserved.
    custom_ca = tmp_path / "custom.pem"
    custom_ca.write_text("custom\n", encoding="utf-8")
    monkeypatch.setenv("SSL_CERT_FILE", str(custom_ca))
    binary_entry._ensure_tls_ca_bundle()
    assert os.environ["SSL_CERT_FILE"] == str(custom_ca)


def test_cli_install_updates_stale_repo_root_for_frozen_binary_upgrade(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bundle = tmp_path / "tokenguard-v0.3.1-macos"
    exe = _make_fake_binary_bundle(bundle)
    state_dir = tmp_path / "state"
    stale_repo = tmp_path / "deleted_old_repo"

    config.save_config(
        config.PluginConfig(
            state_dir=str(state_dir),
            repo_root=str(stale_repo),
            python_exe=str(stale_repo / "python3"),
        )
    )

    rc = cli.main(
        [
            "install",
            "--state-dir",
            str(state_dir),
            "--hosts",
            "claude,codex,dsh",
            "--python-exe",
            str(exe),
            "--claude-settings",
            str(tmp_path / "claude.json"),
            "--codex-home",
            str(tmp_path / "codex"),
            "--dsh-home",
            str(tmp_path / "dsh"),
            "--local-only",
            "--json",
        ]
    )
    assert rc == 0
    upgraded = config.load_config(state_dir)
    assert Path(upgraded.repo_root).resolve() == bundle.resolve()
    assert Path(upgraded.python_exe).resolve() == exe.resolve()
    dsh_yml = (tmp_path / "dsh" / "cordis.patch.yml").read_text(encoding="utf-8")
    assert "dsh-plugin/index.mjs" in dsh_yml
    assert "deleted_old_repo" not in dsh_yml

    # Direct frozen binary invocation without --python-exe also refreshes both.
    bundle2 = tmp_path / "tokenguard-v0.3.2-macos"
    exe2 = _make_fake_binary_bundle(bundle2)
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", str(exe2))
    rc2 = cli.main(
        [
            "install",
            "--state-dir",
            str(state_dir),
            "--hosts",
            "dsh",
            "--dsh-home",
            str(tmp_path / "dsh2"),
            "--local-only",
            "--json",
        ]
    )
    assert rc2 == 0
    upgraded2 = config.load_config(state_dir)
    assert Path(upgraded2.repo_root).resolve() == bundle2.resolve()
    assert Path(upgraded2.python_exe).resolve() == exe2.resolve()


def test_cli_start_and_invoke_hook_use_frozen_subcommands(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bundle = tmp_path / "bundle"
    exe = _make_fake_binary_bundle(bundle)
    state_dir = tmp_path / "state"
    cfg = config.PluginConfig(
        state_dir=str(state_dir),
        repo_root=str(bundle),
        python_exe=str(exe),
    )
    config.save_config(cfg)

    seen_run: list[list[str]] = []

    def _fake_run(cmd, **kwargs):
        seen_run.append(list(cmd))
        return subprocess.CompletedProcess(
            args=cmd, returncode=0, stdout=b"{}\n", stderr=b""
        )

    monkeypatch.setattr(cli.subprocess, "run", _fake_run)
    res = cli._invoke_hook(cfg, state_dir, "claude", {"hook_event_name": "Stop"})
    assert res["ok"] is True
    assert seen_run == [
        [str(exe), "_hook", "--host", "claude", "--state-dir", str(state_dir)]
    ]

    seen_popen: list[list[str]] = []
    ping_calls = {"n": 0}

    def _fake_ping(_state_dir, timeout_ms=500):
        ping_calls["n"] += 1
        if ping_calls["n"] == 1:
            return None
        return {"ok": True, "pid": 4242, "mode": "active", "semantic_mode": "local_only"}

    def _fake_popen(cmd, **kwargs):
        seen_popen.append(list(cmd))
        return types.SimpleNamespace(pid=4242)

    monkeypatch.setattr(cli, "_ping_body", _fake_ping)
    monkeypatch.setattr(cli.subprocess, "Popen", _fake_popen)
    code, payload = cli._cmd_start(types.SimpleNamespace(), state_dir)
    assert code == 0 and payload["ok"] is True
    assert seen_popen == [[str(exe), "_daemon", "--state-dir", str(state_dir)]]


def test_llm_client_frozen_config_import_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.common import llm_client

    monkeypatch.setattr(llm_client, "_REPO_CONFIG_LOADED", False)
    monkeypatch.setattr(llm_client, "_REPO_CONFIG_CACHE", None)
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    monkeypatch.setattr(sys, "frozen", True, raising=False)

    fake_cfg = types.SimpleNamespace(
        ACTIVE_LLM="deepseek",
        LLM_PROVIDERS={
            "deepseek": {
                "api_key": "frozen-key",
                "base_url": "https://api.deepseek.com",
                "model": "deepseek-chat",
            }
        },
        ANALYSIS_API_KEY="frozen-key",
    )
    monkeypatch.setattr(llm_client.Path, "is_file", lambda _self: False)
    monkeypatch.setattr(
        llm_client.importlib,
        "import_module",
        lambda name: fake_cfg if name == "config" else None,
    )
    loaded = llm_client._load_repo_config()
    assert loaded is fake_cfg

    # Shallow __file__ path (fewer than 3 parents) still reaches frozen fallback.
    monkeypatch.setattr(llm_client, "_REPO_CONFIG_LOADED", False)
    monkeypatch.setattr(llm_client, "_REPO_CONFIG_CACHE", None)
    monkeypatch.setattr(llm_client, "__file__", "/llm_client.pyc")
    assert llm_client._load_repo_config() is fake_cfg


@pytest.mark.skipif(os.name == "nt", reason="POSIX shell binary installer test")
def test_install_sh_binary_bundle_mode_requires_no_python(tmp_path: Path) -> None:
    bundle = tmp_path / "tokenguard-v0.3.0-macos"
    exe = _make_fake_binary_bundle(bundle)
    shutil.copy2(REPO_ROOT / "install.sh", bundle / "install.sh")
    os.chmod(bundle / "install.sh", 0o755)

    home = tmp_path / "home"
    home.mkdir()
    state_dir = tmp_path / "state"
    # Minimal PATH without python3.11+ to prove binary bundle mode needs zero Python.
    env = {
        "PATH": "/usr/bin:/bin",
        "HOME": str(home),
        "CODEX_HOME": str(home / ".codex"),
        "DSH_HOME": str(home / ".dsh"),
    }

    proc = subprocess.run(
        [
            "sh",
            str(bundle / "install.sh"),
            "--dry-run",
            "--hosts",
            "claude,codex,dsh",
            "--state-dir",
            str(state_dir),
        ],
        cwd=str(bundle),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"
    assert "pip install" not in proc.stdout
    assert f"[dry-run] {exe} install --hosts claude,codex,dsh --python-exe {exe} --start" in proc.stdout
    assert f"[dry-run] {exe} doctor --state-dir {state_dir}" in proc.stdout
    assert not state_dir.exists()

    uninst = subprocess.run(
        [
            "sh",
            str(bundle / "install.sh"),
            "--uninstall",
            "--dry-run",
            "--state-dir",
            str(state_dir),
        ],
        cwd=str(bundle),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert uninst.returncode == 0, uninst.stderr
    assert f"[dry-run] {exe} stop --state-dir {state_dir}" in uninst.stdout
    assert f"[dry-run] {exe} uninstall --hosts claude,codex,dsh --state-dir {state_dir}" in uninst.stdout

    # Non-executable bin/tokenguard (e.g. extracted via zip tool that drops +x)
    # in a path with spaces is still detected as a binary bundle (never pip).
    spaced = tmp_path / "my folder" / "tokenguard-v0.3.1-macos"
    spaced_exe = _make_fake_binary_bundle(spaced)
    os.chmod(spaced_exe, 0o644)
    shutil.copy2(REPO_ROOT / "install.sh", spaced / "install.sh")
    os.chmod(spaced / "install.sh", 0o755)
    spaced_proc = subprocess.run(
        [
            "sh",
            str(spaced / "install.sh"),
            "--dry-run",
            "--hosts",
            "claude",
            "--state-dir",
            str(tmp_path / "spaced_state"),
        ],
        cwd=str(spaced),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert spaced_proc.returncode == 0, spaced_proc.stderr
    assert "pip install" not in spaced_proc.stdout
    assert f'"{spaced_exe}" savings --watch' in spaced_proc.stdout


def test_audit_sourceless_tree_and_release_workflow_contract(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    builder = _load_module(
        "_test_build_binary_release",
        REPO_ROOT / "tools" / "build_binary_release.py",
    )

    assert builder.SUPPORTED_PLATFORMS == (
        "windows",
        "macos-arm64",
        "macos-x64",
        "linux",
    )

    # Host platform auto-detection covers Windows, Apple Silicon, Intel Mac, and Linux.
    monkeypatch.setattr(builder.sys, "platform", "darwin")
    monkeypatch.setattr(builder.py_platform, "machine", lambda: "arm64")
    assert builder._detect_host_platform() == "macos-arm64"
    monkeypatch.setattr(builder.py_platform, "machine", lambda: "x86_64")
    assert builder._detect_host_platform() == "macos-x64"
    with pytest.raises(ValueError, match="Cross-compiling"):
        builder.build_binary_package(
            REPO_ROOT, tmp_path / "cross", target_platform="macos-arm64"
        )
    monkeypatch.setattr(builder.sys, "platform", "win32")
    assert builder._detect_host_platform() == "windows"
    monkeypatch.setattr(builder.sys, "platform", "linux")
    assert builder._detect_host_platform() == "linux"

    # Bundled bilingual READMEs derive from the full canonical repo READMEs,
    # keeping all 10 major sections, rendered QR image, USD/CNY examples,
    # installer flags, and synchronized versions without broken archive links.
    intel_en = builder._binary_readme_text("0.3.1", "macos-x64")
    intel_zh = builder._binary_readme_zh_text("0.3.1", "macos-x64")
    win_en = builder._binary_readme_text("0.3.1", "windows")
    assert "macOS (Intel / x86_64)" in intel_en
    assert "xattr -dr com.apple.quarantine" in intel_en
    assert "./README_ZH.md" in intel_en
    assert '<img src="./assets/wechat-group-qr.jpg"' in intel_en
    assert "tokenguard-v0.3.1-macos-x64.tar.gz" in intel_en
    assert "Windows (x64)" in win_en
    assert "macOS（Intel / x86_64）" in intel_zh
    assert "xattr -dr com.apple.quarantine" in intel_zh
    assert "./README.md" in intel_zh
    assert '<img src="./assets/wechat-group-qr.jpg"' in intel_zh
    assert "tokenguard-v0.3.1-macos-x64.tar.gz" in intel_zh
    assert "智能体" not in intel_zh
    for heading in builder._REQUIRED_EN_README_SECTIONS:
        assert heading in intel_en, f"Missing EN heading {heading!r}"
    for heading in builder._REQUIRED_ZH_README_SECTIONS:
        assert heading in intel_zh, f"Missing ZH heading {heading!r}"
    for doc_text in (intel_en, intel_zh):
        assert "--no-trust-codex-hooks" in doc_text
        assert "--dry-run" in doc_text
        assert "0600" in doc_text
        assert "¥3.6206" in doc_text
        assert "https://github.com/Smartisa/agent-token-tracker/releases" in doc_text
        assert "https://github.com/Smartisa/agent-token-tracker/blob/main/EVALUATION.md" in doc_text
        assert "(../../releases)" not in doc_text
        assert "(./EVALUATION.md)" not in doc_text
        assert "pip install -e ." not in doc_text

    clean = tmp_path / "clean_bundle"
    _make_fake_binary_bundle(clean)
    (clean / "README.md").write_text("# TokenGuard\n", encoding="utf-8")
    audit = builder.audit_sourceless_tree(clean)
    assert audit["sourceless_ok"] is True

    # Any leaked .py file must fail loudly.
    leaked_py = clean / "bin" / "_internal" / "leak.py"
    leaked_py.write_text("print('leak')\n", encoding="utf-8")
    with pytest.raises(AssertionError, match="Source files leaked"):
        builder.audit_sourceless_tree(clean)
    leaked_py.unlink()

    # Any leaked .ts file must fail loudly.
    leaked_ts = clean / "dsh-plugin" / "index.ts"
    leaked_ts.write_text("export {};\n", encoding="utf-8")
    with pytest.raises(AssertionError, match="Source files leaked"):
        builder.audit_sourceless_tree(clean)
    leaked_ts.unlink()

    # Any leaked src/ directory must fail loudly.
    (clean / "src").mkdir()
    with pytest.raises(AssertionError, match="Forbidden source-tree entries"):
        builder.audit_sourceless_tree(clean)

    # Path-leak scanner flags leaked local paths and developer handles.
    leak_dir = tmp_path / "leak_scan"
    leak_dir.mkdir()
    (leak_dir / "README.md").write_text("clean\n", encoding="utf-8")
    assert builder._scan_path_leaks(leak_dir) == []
    (leak_dir / "README.md").write_text(
        "path=/" + "Users" + "/jdoe/repo\n", encoding="utf-8"
    )
    assert builder._scan_path_leaks(leak_dir)

    # Default version matches pyproject.toml.
    import tomllib

    pyproject_ver = tomllib.loads(
        (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    )["project"]["version"]
    assert builder.DEFAULT_VERSION == pyproject_ver

    # Validate .github/workflows/release.yml when running in the full repo
    # (unpacked third-party eval bundles intentionally exclude .github/).
    wf_path = REPO_ROOT / ".github" / "workflows" / "release.yml"
    if wf_path.is_file():
        wf_text = wf_path.read_text(encoding="utf-8")
        wf = yaml.safe_load(wf_text)
        triggers = wf.get("on", wf.get(True))
        assert "pull_request" in triggers
        assert "build_binary_release.py" in wf_text
        assert "pip wheel" not in wf_text
        matrix_map = {
            entry["platform"]: entry["os"]
            for entry in wf["jobs"]["build-and-verify"]["strategy"]["matrix"]["include"]
        }
        assert matrix_map == {
            "windows": "windows-latest",
            "macos-arm64": "macos-latest",
            "macos-x64": "macos-15-intel",
            "linux": "ubuntu-latest",
        }
        publish_job = wf["jobs"]["publish-release"]
        assert "pull_request" not in str(publish_job.get("if", ""))
        assert "inputs.publish_release" in str(publish_job.get("if", ""))

    # Verify top-level README.md and README_ZH.md stay synced with sourceless assets.
    for doc_name in ("README.md", "README_ZH.md"):
        doc_text = (REPO_ROOT / doc_name).read_text(encoding="utf-8")
        for expected in (
            f"tokenguard-v{pyproject_ver}-windows.zip",
            f"tokenguard-v{pyproject_ver}-macos-arm64.tar.gz",
            f"tokenguard-v{pyproject_ver}-macos-x64.tar.gz",
            f"tokenguard-v{pyproject_ver}-linux.tar.gz",
            "SHA256SUMS.txt",
        ):
            assert expected in doc_text, f"Missing {expected!r} in {doc_name}"
        assert f"tokenguard-eval-v{pyproject_ver}-" not in doc_text, (
            f"Stale eval archive filename left in {doc_name}"
        )
        assert ".whl" not in doc_text, f"Stale wheel reference left in {doc_name}"
