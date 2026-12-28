"""Five-host installation and static semantic diagnostics in an isolated home."""

from __future__ import annotations

import json
import os
import socket
import subprocess
from pathlib import Path

import pytest

from src.harness.user_plugin import cli, installer, judge_router
from src.harness.user_plugin.config import PluginConfig, config_path, load_config, load_manifest
from src.harness.user_plugin.host_metadata import HOST_METADATA_TABLE, PRODUCT_HOSTS


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / ".codex"))
    monkeypatch.setenv("DSH_HOME", str(tmp_path / ".dsh"))
    monkeypatch.setenv("PATH", str(tmp_path))
    for metadata in HOST_METADATA_TABLE.values():
        for name in metadata.env_api_key_candidates:
            monkeypatch.delenv(name, raising=False)
    return tmp_path


def _run(capsys, state, command, *args):
    code = cli.main([command, "--state-dir", str(state), "--json", *args])
    output = capsys.readouterr()
    assert code == 0, output.out
    return json.loads(output.out), output.err


@pytest.mark.parametrize("existing", [False, True])
def test_hook_round_trip_and_reinstall(home, existing):
    state = home / "state with spaces"
    cfg = PluginConfig(state_dir=str(state))
    hosts = ("antigravity", "cursor")
    ag = home / ".gemini" / "config" / "hooks.json"
    cursor = home / ".cursor" / "hooks.json"
    paths = {"antigravity_hooks_path": ag, "cursor_hooks_path": cursor}
    originals = {
        ag: b'{"other":{"enabled":false}}\r\n',
        cursor: b'{"version":1,"hooks":{"stop":[{"command":"echo keep"}]}}\r\n',
    }
    if existing:
        for path, content in originals.items():
            path.parent.mkdir(parents=True)
            path.write_bytes(content)

    result = installer.install_hosts(cfg, hosts=hosts, **paths)
    assert result["ok"]
    for host, path in zip(hosts, (ag, cursor)):
        command = result[host]["command"]
        assert "-S -I -X utf8" in command
        assert "hook_client.py" in command
        assert f"--host {host} --state-dir" in command
        assert state.as_posix() in command
        data = json.loads(path.read_text(encoding="utf-8"))
        if host == "antigravity":
            assert data["tokenguard"]["SessionStart"][0]["command"] == command
            assert data["tokenguard"]["SessionStart"][0]["timeout"] == 10
        else:
            assert data["hooks"]["sessionStart"][0]["command"] == command
    verified = installer.verify_host_installations(cfg, hosts=hosts, **paths)
    assert verified["all_installed"]
    assert all(verified["hosts"][host]["healthy"] for host in hosts)
    again = installer.install_hosts(cfg, hosts=hosts, **paths)
    assert all(not again[host]["changed"] for host in hosts)
    assert installer.uninstall_hosts(state, hosts=hosts)["ok"]
    assert not load_manifest(state).hosts
    for path, content in originals.items():
        if existing:
            assert path.read_bytes() == content
        else:
            assert not path.exists()


@pytest.mark.parametrize("host", ["antigravity", "cursor"])
def test_console_hook_entry(home, monkeypatch, capsys, host):
    monkeypatch.setenv("TOKENGUARD_BYPASS", "1")
    assert cli.main(["_hook", "--host", host, "--state-dir", str(home)]) == 0
    assert json.loads(capsys.readouterr().out) == {}


def test_frozen_hook_commands(home):
    binary = home / "Program Files" / "tokenguard.exe"
    (binary.parent / "_internal").mkdir(parents=True)
    cfg = PluginConfig(state_dir=str(home / "state dir"), python_exe=str(binary))
    result = installer.install_hosts(cfg, hosts=("antigravity", "cursor"))
    for host, report in result["hosts"].items():
        command = report["command"]
        assert f"_hook --host {host} --state-dir" in command
        assert binary.as_posix() in command
        assert Path(cfg.state_dir).as_posix() in command


@pytest.mark.skipif(os.name != "nt", reason="Windows shell expansion")
def test_windows_special_paths_keep_hook_ownership(home):
    cfg = PluginConfig(state_dir=str(home / "state $name %value%"))
    installer.install_hosts(cfg, hosts=("antigravity", "cursor"))
    assert installer.verify_host_installations(cfg)["all_installed"]
    assert installer.uninstall_hosts(cfg.state_dir, hosts=("antigravity", "cursor"))["ok"]


def test_reinstall_after_user_edit_preserves_edit_on_uninstall(home):
    cfg = PluginConfig(state_dir=str(home / "state"))
    hosts = ("antigravity", "cursor")
    installer.install_hosts(cfg, hosts=hosts)
    paths = [home / ".gemini/config/hooks.json", home / ".cursor/hooks.json"]
    for path in paths:
        data = json.loads(path.read_bytes())
        data["user_setting"] = "keep"
        path.write_text(json.dumps(data), encoding="utf-8")
    installer.install_hosts(cfg, hosts=hosts)
    installer.uninstall_hosts(cfg.state_dir, hosts=hosts)
    ag, cursor = [json.loads(path.read_bytes()) for path in paths]
    assert ag == {"user_setting": "keep"}
    assert cursor == {"version": 1, "hooks": {}, "user_setting": "keep"}


def test_incremental_install_and_partial_uninstall(home, capsys):
    state = home / "state"
    _run(capsys, state, "install", "--hosts", "antigravity")
    _run(capsys, state, "install", "--hosts", "cursor")
    assert set(load_config(state).hosts_enabled) == {"antigravity", "cursor"}
    _run(capsys, state, "uninstall", "--hosts", "antigravity")
    assert load_config(state).hosts_enabled == ("cursor",)
    report, _ = _run(capsys, state, "doctor", "--skip-probe")
    assert set(report["hosts"]["hosts"]) == {"cursor"}
    assert report["hosts"]["hosts"]["cursor"]["active_backend_kind"] == "deterministic"


def test_cli_custom_paths_and_status(home, capsys, monkeypatch):
    state = home / "state"
    ag = home / "custom ag.json"
    cursor = home / "custom cursor.json"
    flags = ["--antigravity-hooks", str(ag), "--cursor-hooks", str(cursor)]
    hosts = ["--hosts", "antigravity,cursor"]
    _run(capsys, state, "install", *hosts, *flags, "--semantic-backend", "native")
    assert load_config(state).hosts_enabled == ("antigravity", "cursor")
    assert load_config(state).semantic.backend == "native"
    monkeypatch.setattr(cli, "_ping_body", lambda *args, **kwargs: {"pid": 1})
    report, _ = _run(capsys, state, "doctor", "--skip-probe", *flags)
    assert report["hosts"]["all_installed"]
    assert set(report["hosts"]["hosts"]) == {"antigravity", "cursor"}
    # Without --skip-probe, unhealthy/undetected Cursor must NOT report ok=True.
    bad_code = cli.main(["doctor", "--state-dir", str(state), "--json", *flags])
    bad_out = json.loads(capsys.readouterr().out)
    assert bad_code == 1
    assert bad_out["probes"]["cursor"]["ok"] is False
    status, _ = _run(capsys, state, "status")
    assert set(status["hosts"]) == set(PRODUCT_HOSTS)
    assert status["hosts"]["cursor"]["installed"]
    _run(capsys, state, "uninstall", *hosts, *flags)
    assert not ag.exists() and not cursor.exists()


@pytest.mark.parametrize("legacy", [[], ["--capture-env-key"], ["--api-key", "test-fake-raw-key"]])
def test_config_only_saves_env_name(home, monkeypatch, capsys, legacy):
    state = home / "state"
    monkeypatch.setenv("TEST_JUDGE_KEY", "test-fake-env-key")
    result, notice = _run(
        capsys, state, "install", "--hosts", "cursor", "--api-key-env", "TEST_JUDGE_KEY", *legacy
    )
    saved = config_path(state).read_text(encoding="utf-8")
    assert json.loads(saved)["api_key_env"] == "TEST_JUDGE_KEY"
    assert json.loads(saved)["api_key"] is None
    assert "test-fake-" not in saved + json.dumps(result) + notice
    assert load_config(state).semantic.allow_host_native
    if "--api-key" in legacy:
        assert "--api-key-env" in notice
        assert load_config(state).semantic_mode_preference == "full"
    else:
        assert load_config(state).semantic_mode_preference == "auto"


def test_auto_and_native_opt_out(home, monkeypatch, capsys):
    state = home / "state"
    (home / ".cursor").mkdir()
    (home / ".gemini" / "antigravity-cli").mkdir(parents=True)
    monkeypatch.setenv("GEMINI_API_KEY", "test-fake-native-key")
    _run(capsys, state, "install", "--hosts", "auto", "--no-host-native")
    cfg = load_config(state)
    assert cfg.hosts_enabled == ("antigravity", "cursor")
    assert not cfg.semantic.allow_host_native
    assert set(load_manifest(state).hosts) == set(cfg.hosts_enabled)
    report, _ = _run(capsys, state, "doctor", "--skip-probe")
    assert report["hosts"]["hosts"]["antigravity"]["active_backend_kind"] == "deterministic"


@pytest.mark.parametrize(
    "backend, expected", [("custom", "custom_api"), ("local_only", "deterministic")]
)
def test_backend_selection(home, monkeypatch, capsys, backend, expected):
    state = home / "state"
    monkeypatch.setenv("TEST_JUDGE_KEY", "test-fake-env-key")
    monkeypatch.setenv("GEMINI_API_KEY", "test-fake-native-key")
    _run(
        capsys, state, "install", "--hosts", "antigravity",
        "--semantic-backend", backend,
        "--api-key-env", "TEST_JUDGE_KEY",
    )
    report, _ = _run(capsys, state, "doctor", "--host", "antigravity", "--skip-probe")
    assert report["hosts"]["hosts"]["antigravity"]["active_backend_kind"] == expected


def test_doctor_uses_static_router_for_all_hosts(home, monkeypatch, capsys):
    state = home / "state"
    for metadata in HOST_METADATA_TABLE.values():
        for name in metadata.env_api_key_candidates:
            monkeypatch.setenv(name, "test-fake-native-key")
    agent = home / ("agent.exe" if os.name == "nt" else "agent")
    agent.touch()
    agent.chmod(0o755)
    _run(capsys, state, "install", "--hosts", "all")
    cfg = load_config(state)
    assert cfg.hosts_enabled == PRODUCT_HOSTS
    assert cfg.semantic_mode_preference == cfg.semantic.backend == "auto"
    assert cfg.semantic.allow_host_native

    def forbidden(*args, **kwargs):
        pytest.fail("doctor attempted a live call")

    monkeypatch.setattr(judge_router.JudgeRouter, "execute", forbidden)
    monkeypatch.setattr(socket.socket, "connect", forbidden)
    monkeypatch.setattr(subprocess, "Popen", forbidden)
    monkeypatch.setattr(cli, "_ping_body", lambda *args, **kwargs: {"pid": 1})
    report, _ = _run(capsys, state, "doctor", "--hosts", "all", "--skip-probe")
    assert "test-fake-native-key" not in json.dumps(report)
    checks = report["hosts"]["hosts"]
    assert set(checks) == set(PRODUCT_HOSTS)
    for host, check in checks.items():
        expected = "host_cli" if host == "cursor" else "host_api"
        assert check["active_backend_kind"] == expected
        if host != "cursor":
            assert check["resolved_model"]
    assert checks["antigravity"]["resolved_model"] == "gemini-2.5-flash"
    assert checks["dsh"]["resolved_model"] == "deepseek-flash"


@pytest.mark.skipif(os.name == "nt", reason="POSIX sh -c execution test")
def test_non_frozen_antigravity_installed_command_runs_under_sh(home):
    state = home / "state with spaces"
    ag = home / ".gemini" / "config" / "hooks.json"
    cfg = PluginConfig(state_dir=str(state))
    result = installer.install_hosts(cfg, hosts=("antigravity",), antigravity_hooks_path=ag)
    installed_cmd = result["antigravity"]["command"]
    payload = {
        "hookEventName": "PreToolUse",
        "conversationId": "sh-probe",
        "cwd": str(home),
        "toolCall": {"id": "c1", "name": "read_file", "args": {"Path": "a.py"}},
    }
    proc = subprocess.run(
        ["/bin/sh", "-c", installed_cmd],
        input=json.dumps(payload).encode("utf-8"),
        capture_output=True,
        timeout=15.0,
    )
    assert proc.returncode == 0, proc.stderr.decode("utf-8", errors="replace")
    assert json.loads(proc.stdout.decode("utf-8")) == {}


def test_install_unsticks_local_only_and_no_host_native(home, capsys):
    state = home / "state"
    _run(capsys, state, "install", "--hosts", "antigravity", "--local-only", "--no-host-native")
    cfg1 = load_config(state)
    assert cfg1.semantic_mode_preference == "local_only"
    assert cfg1.semantic.backend == "local_only"
    assert cfg1.semantic.allow_host_native is False

    _run(capsys, state, "install", "--hosts", "antigravity", "--semantic-mode", "auto")
    cfg2 = load_config(state)
    assert cfg2.semantic_mode_preference == "auto"
    assert cfg2.semantic.backend == "auto"
    assert cfg2.semantic.allow_host_native is True
    assert cfg2.semantic.allow_host_env_credentials is True


def test_doctor_live_probe_catches_broken_antigravity_command_and_reports_agy_cli(
    home, capsys, monkeypatch
):
    state = home / "state"
    ag = home / ".gemini" / "config" / "hooks.json"
    _run(capsys, state, "install", "--hosts", "antigravity", "--antigravity-hooks", str(ag))
    monkeypatch.setattr(cli, "_ping_body", lambda *args, **kwargs: {"pid": 1})

    ok_report, _ = _run(
        capsys, state, "doctor", "--host", "antigravity", "--antigravity-hooks", str(ag)
    )
    assert ok_report["ok"] is True
    assert ok_report["probes"]["antigravity"]["ok"] is True
    assert ok_report["probes"]["antigravity"].get("static") is not True
    assert ok_report["hosts"]["hosts"]["antigravity"]["agy_cli_available"] is False
    assert ok_report["hosts"]["hosts"]["antigravity"]["active_backend_kind"] == "deterministic"

    # Break the installed command -> live probe must catch rc=127.
    broken = json.loads(ag.read_text(encoding="utf-8"))
    for event in ("SessionStart", "PreInvocation", "Stop"):
        broken["tokenguard"][event][0]["command"] = "nonexistent_tokenguard_cmd_xyz _hook"
    for event in ("PreToolUse", "PostToolUse"):
        broken["tokenguard"][event][0]["hooks"][0]["command"] = (
            "nonexistent_tokenguard_cmd_xyz _hook"
        )
    ag.write_text(json.dumps(broken), encoding="utf-8")

    code = cli.main(
        [
            "doctor",
            "--state-dir",
            str(state),
            "--json",
            "--host",
            "antigravity",
            "--antigravity-hooks",
            str(ag),
        ]
    )
    bad_report = json.loads(capsys.readouterr().out)
    assert code == 1
    assert bad_report["ok"] is False
    assert bad_report["probes"]["antigravity"]["ok"] is False


@pytest.mark.parametrize("host", ["antigravity", "cursor"])
def test_savings_cli_accepts_antigravity_and_cursor_hosts(home, capsys, host):
    state = home / "state"
    report, _ = _run(capsys, state, "savings", "--host", host)
    assert report["ok"] is True
