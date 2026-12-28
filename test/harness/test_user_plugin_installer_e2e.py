"""End-to-end tests for the TokenGuard user-plugin installer, CLI, and hosts.

Every test runs strictly inside ``tmp_path``; no real home directory is ever
written to.
"""

from __future__ import annotations

import json
import os
import struct
import subprocess
import sys
from multiprocessing.connection import Client
from pathlib import Path
from typing import Any

import pytest

from src.harness.user_plugin import cli
from src.harness.user_plugin.config import (
    REDACTED_VALUE,
    PluginConfig,
    fail_open_log_path,
    load_config,
    load_manifest,
    save_config,
)
from src.harness.user_plugin.daemon import (
    UserPluginDaemon,
    send_control_request,
)
from src.harness.user_plugin.installer import (
    CLAUDE_HOOK_EVENTS,
    CLAUDE_LIFECYCLE_HOOK_EVENTS,
    CODEX_HOOK_EVENTS,
    CODEX_TRUST_NOTICE,
    DSH_PLUGIN_ID,
    SUPPORTED_HOSTS,
    install_hosts,
    uninstall_hosts,
    verify_host_installations,
)
from src.harness.user_plugin.policy import FULL_PRESET
from src.harness.user_plugin.telemetry import TelemetryLogger

HOOK_CLIENT_PATH = (
    Path(__file__).resolve().parents[2]
    / "src"
    / "harness"
    / "user_plugin"
    / "hook_client.py"
)


def _family() -> str:
    return "AF_PIPE" if os.name == "nt" else "AF_UNIX"


def _base_cfg(state_dir: Path, **overrides: Any) -> PluginConfig:
    values: dict[str, Any] = {
        "state_dir": str(state_dir),
        "api_key": None,
        "api_key_env": "TOKENGUARD_TEST_MISSING_KEY",
        "semantic_mode_preference": "local_only",
        "mode": "active",
    }
    values.update(overrides)
    return PluginConfig(**values)


def _saved_cfg(state_dir: Path, **overrides: Any) -> PluginConfig:
    cfg = _base_cfg(state_dir, **overrides)
    save_config(cfg)
    return cfg


def _run_hook_client(
    host: str,
    state_dir: Path,
    payload: dict[str, Any],
    *,
    env_extra: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[bytes]:
    env = dict(os.environ)
    env.pop("RQ4_RUN_ID", None)
    env.pop("PYTHONIOENCODING", None)
    if env_extra:
        env.update(env_extra)
    return subprocess.run(
        [
            sys.executable,
            "-S",
            "-I",
            "-X",
            "utf8",
            str(HOOK_CLIENT_PATH),
            "--host",
            host,
            "--state-dir",
            str(state_dir),
        ],
        input=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        capture_output=True,
        env=env,
        timeout=20.0,
    )


def _send_wire(
    address: str, host: str, event: dict[str, Any], *, timeout: float = 5.0
) -> dict[str, Any]:
    conn = Client(address, family=_family())
    try:
        body = json.dumps(
            {"host": host, "event": event},
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        conn.send_bytes(struct.pack(">I", len(body)) + body)
        assert conn.poll(timeout), "wire request timed out"
        frame = conn.recv_bytes()
        length = struct.unpack(">I", frame[:4])[0]
        return json.loads(frame[4 : 4 + length].decode("utf-8"))
    finally:
        conn.close()


def _dsh_event(
    event_name: str,
    session_id: str,
    run_id: str,
    agent_id: str,
    cwd: str,
    call_id: str,
    *,
    with_output: bool = False,
) -> dict[str, Any]:
    event: dict[str, Any] = {
        "event": event_name,
        "session_id": session_id,
        "run_id": run_id,
        "turn_id": "turn-1",
        "cwd": cwd,
        "call_id": call_id,
        "attempt_id": call_id,
        "agent_id": agent_id,
        "tool_name": "read",
        "tool_input": {"path": str(Path(cwd) / "probe.py")},
        "is_final_deliverable": False,
        "generation": 0,
    }
    if with_output:
        event["is_error"] = False
        event["tool_output"] = {"content": "line\n" * 5}
    return event


def _backup_glob(target: Path) -> list[Path]:
    return sorted(target.parent.glob(f"{target.name}.tokenguard.bak.*"))


# ---------------------------------------------------------------------------
# 1. Lossless, idempotent, reversible install/uninstall
# ---------------------------------------------------------------------------


def test_installer_lossless_idempotent_and_reversible(tmp_path: Path) -> None:
    state_dir = tmp_path / "state"
    claude_settings = tmp_path / "claude" / "settings.json"
    claude_settings.parent.mkdir(parents=True)
    original_claude = {
        "theme": "dark",
        "hooks": {
            "PreToolUse": [
                {
                    "matcher": "Bash",
                    "hooks": [
                        {"type": "command", "command": "echo user-claude"}
                    ],
                }
            ]
        },
    }
    claude_settings.write_text(
        json.dumps(original_claude, indent=2), encoding="utf-8"
    )

    codex_home = tmp_path / "codex"
    codex_home.mkdir(parents=True)
    codex_hooks = codex_home / "hooks.json"
    original_codex = {
        "hooks": {
            "PreToolUse": [
                {
                    "matcher": "Bash",
                    "hooks": [
                        {"type": "command", "command": "echo user-codex"}
                    ],
                }
            ]
        }
    }
    codex_hooks.write_text(
        json.dumps(original_codex, indent=2), encoding="utf-8"
    )
    codex_config = codex_home / "config.toml"
    codex_config.write_text(
        "# keep this comment\n"
        "[model]\n"
        'name = "deepseek"\n',
        encoding="utf-8",
    )

    dsh_home = tmp_path / "dsh"
    dsh_home.mkdir(parents=True)
    dsh_patch = dsh_home / "cordis.patch.yml"
    dsh_patch.write_text(
        "# keep dsh comment\n"
        "- id: user-plugin\n"
        "  name: 'user-entry.ts'\n",
        encoding="utf-8",
    )

    cfg = _base_cfg(state_dir)
    report = install_hosts(
        cfg,
        claude_settings_path=claude_settings,
        codex_home=codex_home,
        dsh_home=dsh_home,
    )
    for host in SUPPORTED_HOSTS:
        assert report["hosts"][host]["ok"] is True
        assert report["hosts"][host]["installed"] is True
        assert report["hosts"][host]["changed"] is True

    # Claude settings preserved, no marker keys, all 10 Claude events installed.
    claude_data = json.loads(claude_settings.read_text(encoding="utf-8"))
    assert claude_data["theme"] == "dark"
    assert set(claude_data) == {"theme", "hooks"}
    claude_hooks = claude_data["hooks"]
    assert set(claude_hooks) == set(CLAUDE_HOOK_EVENTS)
    assert len(claude_hooks) == 10
    for event in CLAUDE_HOOK_EVENTS:
        entries = claude_hooks[event]
        for wrapper in entries:
            assert set(wrapper) <= {"matcher", "hooks"}
            if event in CLAUDE_LIFECYCLE_HOOK_EVENTS:
                assert "matcher" not in wrapper
            for hook in wrapper["hooks"]:
                assert set(hook) == {"type", "command"}

    # Codex hooks preserved, no marker keys, ONLY the 6 Codex events installed
    # (zero PostToolUseFailure and zero Claude lifecycle event leakage).
    codex_data = json.loads(codex_hooks.read_text(encoding="utf-8"))
    assert set(codex_data) == {"hooks"}
    assert set(codex_data["hooks"]) == set(CODEX_HOOK_EVENTS)
    assert len(codex_data["hooks"]) == 6
    assert "PostToolUseFailure" not in codex_data["hooks"]
    assert set(codex_data["hooks"]).isdisjoint(CLAUDE_LIFECYCLE_HOOK_EVENTS)
    for event in CODEX_HOOK_EVENTS:
        wrapper_count = len(codex_data["hooks"][event])
        expected_wrappers = 2 if event == "PreToolUse" else 1
        assert wrapper_count == expected_wrappers
        for wrapper in codex_data["hooks"][event]:
            assert set(wrapper) <= {"matcher", "hooks"}
            for hook in wrapper["hooks"]:
                assert set(hook) == {"type", "command"}
    assert "echo user-codex" in json.dumps(codex_data)

    # Codex config.toml keeps comments and gains features.hooks = true.
    toml_text = codex_config.read_text(encoding="utf-8")
    assert "# keep this comment" in toml_text
    assert "[model]" in toml_text
    assert "[features]" in toml_text
    assert "hooks = true" in toml_text
    assert report["hosts"]["codex"]["features_hooks_enabled"] is True
    assert report["hosts"]["codex"]["trust_notice"] == CODEX_TRUST_NOTICE

    # DSH patch keeps comments; appended rq4 entry is parseable.
    dsh_text = dsh_patch.read_text(encoding="utf-8")
    assert "# keep dsh comment" in dsh_text
    assert "user-entry.ts" in dsh_text
    assert f"id: {DSH_PLUGIN_ID}" in dsh_text

    # Backups exist for all four pre-existing files and are in the manifest.
    for target in (claude_settings, codex_hooks, codex_config, dsh_patch):
        backups = _backup_glob(target)
        assert len(backups) == 1
    manifest = load_manifest(state_dir)
    assert len(manifest.get_host("claude").backup_paths) == 1
    assert len(manifest.get_host("codex").backup_paths) == 2
    assert len(manifest.get_host("dsh").backup_paths) == 1
    recorded_backups = {
        path
        for host in SUPPORTED_HOSTS
        for path in manifest.get_host(host).backup_paths
    }
    for target in (claude_settings, codex_hooks, codex_config, dsh_patch):
        assert str(_backup_glob(target)[0]) in recorded_backups

    verify = verify_host_installations(
        cfg,
        claude_settings_path=claude_settings,
        codex_home=codex_home,
        dsh_home=dsh_home,
    )
    assert verify["all_installed"] is True

    # Second install is a pure no-op with no new backups or duplicates.
    report2 = install_hosts(
        cfg,
        claude_settings_path=claude_settings,
        codex_home=codex_home,
        dsh_home=dsh_home,
    )
    for host in SUPPORTED_HOSTS:
        assert report2["hosts"][host]["changed"] is False
    for target in (claude_settings, codex_hooks, codex_config, dsh_patch):
        assert len(_backup_glob(target)) == 1
    claude_again = json.loads(claude_settings.read_text(encoding="utf-8"))
    assert claude_again == claude_data
    codex_again = json.loads(codex_hooks.read_text(encoding="utf-8"))
    assert codex_again == codex_data
    assert dsh_patch.read_text(encoding="utf-8") == dsh_text
    assert codex_config.read_text(encoding="utf-8") == toml_text

    # Uninstall removes only TokenGuard entries and preserves everything else.
    codex_config_before_uninstall = codex_config.read_text(encoding="utf-8")
    uninstall_hosts(
        state_dir,
        claude_settings_path=claude_settings,
        codex_home=codex_home,
        dsh_home=dsh_home,
    )
    assert (
        json.loads(claude_settings.read_text(encoding="utf-8"))
        == original_claude
    )
    assert (
        json.loads(codex_hooks.read_text(encoding="utf-8"))
        == original_codex
    )
    assert (
        codex_config.read_text(encoding="utf-8")
        == codex_config_before_uninstall
    )
    dsh_after = dsh_patch.read_text(encoding="utf-8")
    assert "# keep dsh comment" in dsh_after
    assert "user-entry.ts" in dsh_after
    assert f"id: {DSH_PLUGIN_ID}" not in dsh_after
    manifest_after = load_manifest(state_dir)
    for host in SUPPORTED_HOSTS:
        assert manifest_after.get_host(host) is None


# ---------------------------------------------------------------------------
# 2. Codex explicit features.hooks = false opt-out
# ---------------------------------------------------------------------------


def test_installer_codex_respects_explicit_hooks_false(
    tmp_path: Path,
) -> None:
    state_dir = tmp_path / "state"
    codex_home = tmp_path / "codex"
    codex_home.mkdir(parents=True)
    config_toml = codex_home / "config.toml"
    config_toml.write_text(
        "# keep comment\n[features]\nhooks = false  # user opt-out\n",
        encoding="utf-8",
    )
    cfg = _base_cfg(state_dir)

    report = install_hosts(
        cfg, hosts=["codex"], codex_home=codex_home, force=False
    )
    codex_report = report["hosts"]["codex"]
    assert "codex_hooks_explicitly_disabled" in codex_report["warnings"]
    assert codex_report["features_hooks_enabled"] is False
    text = config_toml.read_text(encoding="utf-8")
    assert "# keep comment" in text
    assert "hooks = false  # user opt-out" in text

    report_force = install_hosts(
        cfg, hosts=["codex"], codex_home=codex_home, force=True
    )
    codex_force = report_force["hosts"]["codex"]
    assert codex_force["features_hooks_enabled"] is True
    assert "codex_hooks_explicitly_disabled" not in codex_force["warnings"]
    text_force = config_toml.read_text(encoding="utf-8")
    assert "# keep comment" in text_force
    assert "hooks = true  # user opt-out" in text_force


# ---------------------------------------------------------------------------
# 3. CLI install: full mode, redaction, local-only, and no-key fallback
# ---------------------------------------------------------------------------


def test_cli_install_full_mode_redaction_and_local_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    secret = "sk-secret-test-9876543210"

    state1 = tmp_path / "state1"
    rc = cli.main(
        [
            "install",
            "--state-dir",
            str(state1),
            "--api-key",
            secret,
            "--claude-settings",
            str(tmp_path / "c1" / "settings.json"),
            "--codex-home",
            str(tmp_path / "co1"),
            "--dsh-home",
            str(tmp_path / "d1"),
            "--json",
        ]
    )
    captured = capsys.readouterr()
    assert rc == 0
    assert secret not in captured.out
    assert secret not in captured.err
    payload = json.loads(captured.out)
    assert payload["config"]["api_key"] == REDACTED_VALUE
    cfg1 = load_config(state1)
    assert cfg1.semantic_mode_preference == "full"
    # P0 security invariant: raw --api-key is never persisted to plugin_config.json.
    assert cfg1.api_key is None
    assert secret not in (state1 / "plugin_config.json").read_text(encoding="utf-8")

    state2 = tmp_path / "state2"
    rc2 = cli.main(
        [
            "install",
            "--state-dir",
            str(state2),
            "--local-only",
            "--claude-settings",
            str(tmp_path / "c2" / "settings.json"),
            "--codex-home",
            str(tmp_path / "co2"),
            "--dsh-home",
            str(tmp_path / "d2"),
            "--json",
        ]
    )
    payload2 = json.loads(capsys.readouterr().out)
    assert rc2 == 0
    assert payload2["effective_semantic_mode"] == "local_only"
    cfg2 = load_config(state2)
    assert cfg2.semantic_mode_preference == "local_only"
    assert cfg2.preset == FULL_PRESET

    state3 = tmp_path / "state3"
    rc3 = cli.main(
        [
            "install",
            "--state-dir",
            str(state3),
            "--claude-settings",
            str(tmp_path / "c3" / "settings.json"),
            "--codex-home",
            str(tmp_path / "co3"),
            "--dsh-home",
            str(tmp_path / "d3"),
            "--json",
        ]
    )
    capsys.readouterr()
    assert rc3 == 0
    cfg3 = load_config(state3)
    assert cfg3.semantic_mode_preference == "auto"
    assert cfg3.api_key is None


# ---------------------------------------------------------------------------
# 4. Live pipe E2E across Claude, Codex, DSH, and multiple turns
# ---------------------------------------------------------------------------


def test_live_pipe_claude_codex_dsh_multiturn_e2e(tmp_path: Path) -> None:
    state_dir = tmp_path / "state"
    cfg = _saved_cfg(state_dir, mode="active")
    daemon = UserPluginDaemon(cfg, max_workers=4)
    daemon.start_background()
    try:
        # Claude full lifecycle.
        claude_session = "e2e-claude"
        claude_events: list[tuple[str, dict[str, Any]]] = [
            (
                "UserPromptSubmit",
                {
                    "hook_event_name": "UserPromptSubmit",
                    "session_id": claude_session,
                    "turn_id": "turn-1",
                    "prompt": "inspect the repository",
                    "cwd": str(tmp_path),
                },
            ),
            (
                "PreToolUse",
                {
                    "hook_event_name": "PreToolUse",
                    "session_id": claude_session,
                    "turn_id": "turn-1",
                    "cwd": str(tmp_path),
                    "tool_name": "Read",
                    "tool_input": {
                        "file_path": str(tmp_path / "sample.py")
                    },
                    "tool_use_id": "call-1",
                },
            ),
            (
                "PostToolUse",
                {
                    "hook_event_name": "PostToolUse",
                    "session_id": claude_session,
                    "turn_id": "turn-1",
                    "cwd": str(tmp_path),
                    "tool_name": "Read",
                    "tool_input": {
                        "file_path": str(tmp_path / "sample.py")
                    },
                    "tool_use_id": "call-1",
                    "tool_response": {"content": "print('hi')\n"},
                },
            ),
            (
                "Stop",
                {
                    "hook_event_name": "Stop",
                    "session_id": claude_session,
                    "cwd": str(tmp_path),
                },
            ),
        ]
        for name, payload in claude_events:
            proc = _run_hook_client("claude", state_dir, payload)
            assert proc.returncode == 0
            assert proc.stderr == b""
            parsed = json.loads(proc.stdout.decode("utf-8"))
            assert isinstance(parsed, dict)
            if name == "Stop":
                assert parsed == {}

        # Codex full lifecycle.
        codex_session = "e2e-codex"
        codex_events: list[tuple[str, dict[str, Any]]] = [
            (
                "UserPromptSubmit",
                {
                    "hook_event_name": "UserPromptSubmit",
                    "session_id": codex_session,
                    "turn_id": "turn-1",
                    "prompt": "inspect the repository",
                    "cwd": str(tmp_path),
                },
            ),
            (
                "PreToolUse",
                {
                    "hook_event_name": "PreToolUse",
                    "session_id": codex_session,
                    "turn_id": "turn-1",
                    "cwd": str(tmp_path),
                    "tool_name": "read_file",
                    "tool_input": {
                        "path": str(tmp_path / "sample.py")
                    },
                    "tool_use_id": "call-1",
                },
            ),
            (
                "PostToolUse",
                {
                    "hook_event_name": "PostToolUse",
                    "session_id": codex_session,
                    "turn_id": "turn-1",
                    "cwd": str(tmp_path),
                    "tool_name": "read_file",
                    "tool_input": {
                        "path": str(tmp_path / "sample.py")
                    },
                    "tool_use_id": "call-1",
                    "tool_output": {"content": "print('hi')\n"},
                },
            ),
            (
                "Stop",
                {
                    "hook_event_name": "Stop",
                    "session_id": codex_session,
                    "cwd": str(tmp_path),
                },
            ),
        ]
        for name, payload in codex_events:
            proc = _run_hook_client("codex", state_dir, payload)
            assert proc.returncode == 0
            assert proc.stderr == b""
            parsed = json.loads(proc.stdout.decode("utf-8"))
            assert isinstance(parsed, dict)
            assert parsed.get("decision") != "block"

        # Three consecutive independent Claude turns.
        multi_session = "e2e-multi-turn"
        for turn in range(1, 4):
            prompt_proc = _run_hook_client(
                "claude",
                state_dir,
                {
                    "hook_event_name": "UserPromptSubmit",
                    "session_id": multi_session,
                    "turn_id": f"turn-{turn}",
                    "prompt": f"turn {turn} prompt",
                    "cwd": str(tmp_path),
                },
            )
            assert prompt_proc.returncode == 0
            assert isinstance(
                json.loads(prompt_proc.stdout.decode("utf-8")), dict
            )
            stop_proc = _run_hook_client(
                "claude",
                state_dir,
                {
                    "hook_event_name": "Stop",
                    "session_id": multi_session,
                    "cwd": str(tmp_path),
                },
            )
            assert stop_proc.returncode == 0
            assert json.loads(stop_proc.stdout.decode("utf-8")) == {}

        multi_prompts = [
            event
            for event in TelemetryLogger(state_dir).read_events()
            if event.get("session_id") == multi_session
            and event.get("hook_event_name") == "UserPromptSubmit"
        ]
        assert len(multi_prompts) == 3

        # DSH direct framed wire roundtrip.
        pre = _send_wire(
            daemon.address,
            "dsh",
            _dsh_event(
                "tools/pre-execute",
                "e2e-dsh",
                "run-e2e",
                "agent-e2e",
                str(tmp_path),
                "call-e2e-1",
            ),
        )
        assert pre["body"] == {"decision": "allow"}
        post = _send_wire(
            daemon.address,
            "dsh",
            _dsh_event(
                "tools/post-execute",
                "e2e-dsh",
                "run-e2e",
                "agent-e2e",
                str(tmp_path),
                "call-e2e-1",
                with_output=True,
            ),
        )
        assert post["body"] == {}
    finally:
        daemon.stop()


# ---------------------------------------------------------------------------
# 5. RQ4_RUN_ID isolation guard
# ---------------------------------------------------------------------------


def test_rq4_run_id_isolation_e2e(tmp_path: Path) -> None:
    state_dir = tmp_path / "state"
    cfg = _saved_cfg(state_dir, mode="active")
    daemon = UserPluginDaemon(cfg, max_workers=4)
    daemon.start_background()
    try:
        before = send_control_request(state_dir, "status", timeout_ms=1500)
        initial_requests = before["body"]["totals"]["requests"]

        proc = _run_hook_client(
            "claude",
            state_dir,
            {
                "hook_event_name": "PreToolUse",
                "session_id": "rq4-isolated",
                "turn_id": "turn-1",
                "cwd": str(tmp_path),
                "tool_name": "Read",
                "tool_input": {"file_path": str(tmp_path / "a.py")},
                "tool_use_id": "call-1",
            },
            env_extra={"RQ4_RUN_ID": "rq4-live-test"},
        )
        assert proc.returncode == 0
        assert json.loads(proc.stdout.decode("utf-8")) == {}

        after = send_control_request(state_dir, "status", timeout_ms=1500)
        assert after["body"]["totals"]["requests"] == initial_requests
        assert not fail_open_log_path(state_dir).exists()
    finally:
        daemon.stop()


# ---------------------------------------------------------------------------
# 6. RQ5 crossover locking, privacy, and export
# ---------------------------------------------------------------------------


def test_rq5_crossover_privacy_and_export_e2e(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    state_dir = tmp_path / "state"
    cfg = _saved_cfg(state_dir, mode="active")
    daemon = UserPluginDaemon(cfg, max_workers=4)
    daemon.start_background()
    secret_prompt = (
        "SUPER_SECRET_PROMPT_CANARY_sk-canary1234567890"
    )
    try:
        proc_a = _run_hook_client(
            "claude",
            state_dir,
            {
                "hook_event_name": "UserPromptSubmit",
                "session_id": "sess-a",
                "turn_id": "turn-a-1",
                "prompt": secret_prompt,
                "cwd": str(tmp_path),
            },
        )
        assert proc_a.returncode == 0

        rc_set = cli.main(
            ["set-mode", "observe", "--state-dir", str(state_dir), "--json"]
        )
        assert rc_set == 0
        set_payload = json.loads(capsys.readouterr().out)
        assert "new sessions" in set_payload["semantics"].lower()

        proc_b = _run_hook_client(
            "claude",
            state_dir,
            {
                "hook_event_name": "UserPromptSubmit",
                "session_id": "sess-b",
                "turn_id": "turn-b-1",
                "prompt": secret_prompt,
                "cwd": str(tmp_path),
            },
        )
        assert proc_b.returncode == 0

        with fail_open_log_path(state_dir).open(
            "a", encoding="utf-8", newline="\n"
        ) as handle:
            handle.write(
                json.dumps(
                    {
                        "ts": "2026-01-01T00:00:00Z",
                        "host": "claude",
                        "reason": "daemon_offline",
                        "latency_ms": 1.5,
                    }
                )
                + "\n"
            )
    finally:
        daemon.stop()

    sessions_raw = json.loads(
        (state_dir / "rq5_sessions.json").read_text(encoding="utf-8")
    )
    sessions = sessions_raw["sessions"]
    assert sessions["sess-a"]["condition"] == "active"
    assert sessions["sess-b"]["condition"] == "observe"

    out_dir = tmp_path / "export"
    rc_export = cli.main(
        [
            "export-rq5",
            "--state-dir",
            str(state_dir),
            "--out",
            str(out_dir),
            "--json",
        ]
    )
    capsys.readouterr()
    assert rc_export == 0
    jsonl_path = out_dir / "rq5_sessions_export.jsonl"
    csv_path = out_dir / "rq5_sessions_export.csv"
    summary_path = out_dir / "rq5_summary.json"
    assert jsonl_path.is_file()
    assert csv_path.is_file()
    assert summary_path.is_file()

    rows = [
        json.loads(line)
        for line in jsonl_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert {row["root_session_id"] for row in rows} == {
        "sess-a",
        "sess-b",
    }
    token_fields = (
        "input_tokens",
        "output_tokens",
        "cache_read_tokens",
        "cache_write_tokens",
        "reasoning_tokens",
        "total_tokens",
    )
    for row in rows:
        for field in token_fields:
            assert row[field] is None

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["fail_open"]["total_count"] >= 1

    scan_paths = [
        state_dir / "telemetry.jsonl",
        state_dir / "rq5_sessions.json",
        fail_open_log_path(state_dir),
        jsonl_path,
        csv_path,
        summary_path,
    ]
    for path in scan_paths:
        if not path.exists():
            continue
        text = path.read_text(encoding="utf-8")
        assert "SUPER_SECRET_PROMPT_CANARY" not in text
        assert "sk-canary1234567890" not in text


# ---------------------------------------------------------------------------
# 7. CLI status offline and doctor live
# ---------------------------------------------------------------------------


def test_cli_doctor_status_and_offline_handling(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    state_dir = tmp_path / "state"
    rc_status = cli.main(
        ["status", "--state-dir", str(state_dir), "--json"]
    )
    assert rc_status == 0
    status_payload = json.loads(capsys.readouterr().out)
    assert status_payload["daemon"]["running"] is False

    claude_settings = tmp_path / "claude" / "settings.json"
    codex_home = tmp_path / "codex"
    dsh_home = tmp_path / "dsh"
    rc_install = cli.main(
        [
            "install",
            "--state-dir",
            str(state_dir),
            "--local-only",
            "--claude-settings",
            str(claude_settings),
            "--codex-home",
            str(codex_home),
            "--dsh-home",
            str(dsh_home),
            "--json",
        ]
    )
    capsys.readouterr()
    assert rc_install == 0

    cfg = load_config(state_dir)
    daemon = UserPluginDaemon(cfg, max_workers=4)
    daemon.start_background()
    try:
        rc_doctor = cli.main(
            [
                "doctor",
                "--state-dir",
                str(state_dir),
                "--claude-settings",
                str(claude_settings),
                "--codex-home",
                str(codex_home),
                "--dsh-home",
                str(dsh_home),
                "--json",
            ]
        )
        doctor_out = capsys.readouterr().out
        assert rc_doctor == 0
        doctor = json.loads(doctor_out)
        assert doctor["ok"] is True
        assert doctor["daemon"]["running"] is True
        assert doctor["daemon"]["latency_ms"] >= 0
        assert doctor["hosts"]["all_installed"] is True
        assert doctor["probes"]["claude"]["ok"] is True
        assert doctor["probes"]["codex"]["ok"] is True
        assert doctor["probes"]["dsh"]["ok"] is True
    finally:
        daemon.stop()


# ---------------------------------------------------------------------------
# 8. Invalid set-mode is rejected by argparse
# ---------------------------------------------------------------------------


def test_cli_set_mode_invalid_exits_nonzero(tmp_path: Path) -> None:
    with pytest.raises(SystemExit) as excinfo:
        cli.main(["set-mode", "bogus", "--state-dir", str(tmp_path / "s")])
    assert excinfo.value.code != 0
