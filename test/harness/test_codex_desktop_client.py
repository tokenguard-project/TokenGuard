"""Tests for Codex Desktop / IDE Client & CLI parity.

Every test runs strictly inside ``tmp_path``; neither ``~/.codex`` nor
``~/.tokenguard`` is ever touched.
"""

from __future__ import annotations

import json
import time
import tomllib
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from src.engine.agent_adapters.codex import (
    CodexOnlineHookBridge,
    validate_codex_0160_output,
)
from src.engine.agent_adapters.contracts import AgentAdapterContractError
from src.engine.balance.followup import (
    CONTENT_SEARCH_TOOL_ALIASES,
    GLOB_TOOL_ALIASES,
    generic_tool_identity,
)
from src.harness.user_plugin import cli, installer
from src.harness.user_plugin.config import PluginConfig, load_manifest
from src.harness.user_plugin.facts import UserTrustedFactsEnricher
from src.harness.user_plugin.installer import (
    CODEX_HOOK_EVENTS,
    CODEX_TRUST_NOTICE,
    build_codex_hook_command,
    hook_client_path_for,
    install_hosts,
    uninstall_hosts,
    verify_host_installations,
)
from src.harness.user_plugin.policy import build_user_plugin_session
from src.harness.user_plugin.sessions import SessionManager


def _cfg(state_dir: Path, **overrides: Any) -> PluginConfig:
    data: dict[str, Any] = {
        "state_dir": str(state_dir),
        "api_key": None,
        "api_key_env": "TOKENGUARD_TEST_NO_KEY",
        "semantic_mode_preference": "local_only",
        "mode": "active",
    }
    data.update(overrides)
    return PluginConfig(**data)


def _no_clients() -> dict[str, Any]:
    return {
        "desktop_installed": False,
        "desktop_paths": [],
        "desktop_bundled_cli": None,
        "cli_path": None,
        "ide_extensions": [],
    }


def _desktop_clients(cli_path: str = "/fake/codex") -> dict[str, Any]:
    return {
        "desktop_installed": True,
        "desktop_paths": ["/Applications/Codex.app"],
        "desktop_bundled_cli": cli_path,
        "cli_path": "/usr/local/bin/codex",
        "ide_extensions": ["/fake/.vscode/extensions/openai.chatgpt-1.0.0"],
    }


def _write_codex_rollout(path: Path, session_id: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    records = [
        {
            "timestamp": "2026-04-01T10:00:00.000Z",
            "type": "session_meta",
            "payload": {"id": session_id, "model": "gpt-5.4"},
        },
        {
            "timestamp": "2026-04-01T10:00:01.000Z",
            "type": "turn_context",
            "payload": {"model": "gpt-5.4"},
        },
        {
            "timestamp": "2026-04-01T10:00:02.000Z",
            "type": "event_msg",
            "payload": {
                "type": "token_count",
                "info": {
                    "model": "gpt-5.4",
                    "last_token_usage": {
                        "input_tokens": 1200,
                        "cached_input_tokens": 200,
                        "output_tokens": 150,
                        "reasoning_output_tokens": 30,
                        "total_tokens": 1350,
                    },
                    "total_token_usage": {
                        "input_tokens": 1200,
                        "cached_input_tokens": 200,
                        "output_tokens": 150,
                        "reasoning_output_tokens": 30,
                        "total_tokens": 1350,
                    },
                },
            },
        },
    ]
    path.write_text(
        "\n".join(json.dumps(r) for r in records) + "\n",
        encoding="utf-8",
    )


# ---------------------------------------------------------------------------
# 1. Symlinked CODEX_HOME realpath [hooks.state] trust inspection
# ---------------------------------------------------------------------------


def test_symlinked_codex_home_realpath_hooks_state_matching(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(installer, "_detect_codex_clients", _no_clients)

    state_dir = tmp_path / "state"
    real_codex = tmp_path / "real_codex_home"
    real_codex.mkdir(parents=True)
    link_codex = tmp_path / "symlink_codex_home"
    link_codex.symlink_to(real_codex)

    cfg = _cfg(state_dir)
    install_hosts(cfg, hosts=["codex"], codex_home=link_codex)

    cmd = build_codex_hook_command(
        cfg.python_exe, hook_client_path_for(cfg.repo_root), cfg.state_dir
    )
    hooks_json_link = link_codex / "hooks.json"
    hooks_json_real = hooks_json_link.resolve()
    config_toml = real_codex / "config.toml"

    # Writing trust under the un-resolved SYMLINK path must NOT count as trusted.
    symlink_entries = [
        f'[hooks.state.{json.dumps(f"{hooks_json_link}:{installer._codex_event_snake_case(ev)}:0:0")}]\n'
        'enabled = true\n'
        'trusted_hash = "sha256:deadbeef"\n'
        for ev in CODEX_HOOK_EVENTS
    ]
    config_toml.write_text(
        "[features]\nhooks = true\n\n" + "\n".join(symlink_entries),
        encoding="utf-8",
    )

    untrusted_info = installer._inspect_codex_hook_trust(link_codex, cmd)
    assert untrusted_info["source"] == "config_toml_fallback"
    assert untrusted_info["status"] == "untrusted"
    assert len(untrusted_info["untrusted_hook_keys"]) == len(CODEX_HOOK_EVENTS)
    assert all(
        k.startswith(str(hooks_json_real))
        for k in untrusted_info["untrusted_hook_keys"]
    )

    # Writing trust under the REALPATH key must report trusted!
    realpath_entries = [
        f'[hooks.state.{json.dumps(f"{hooks_json_real}:{installer._codex_event_snake_case(ev)}:0:0")}]\n'
        'enabled = true\n'
        'trusted_hash = "sha256:abcdef0123456789"\n'
        for ev in CODEX_HOOK_EVENTS
    ]
    config_toml.write_text(
        "[features]\nhooks = true\n\n" + "\n".join(realpath_entries),
        encoding="utf-8",
    )

    # Without manifest-recorded hashes for the current command, fallback cannot
    # verify the hash and must report "unknown" (P2-06).
    unverified_info = installer._inspect_codex_hook_trust(link_codex, cmd)
    assert unverified_info["status"] == "unknown"

    # Once the manifest records the realpath key hashes for `cmd`, fallback
    # verifies them and reports "trusted" with zero untrusted keys.
    manifest = load_manifest(state_dir)
    record = manifest.get_host("codex")
    assert record is not None
    for ev in CODEX_HOOK_EVENTS:
        record.installed_entries.append(
            {
                "kind": installer._CODEX_TRUST_ENTRY_KIND,
                "key": f"{hooks_json_real}:{installer._codex_event_snake_case(ev)}:0:0",
                "trusted_hash": "sha256:abcdef0123456789",
                "command": cmd,
                "created_by_tokenguard": True,
            }
        )
    installer.save_manifest(manifest, state_dir)

    trusted_info = installer._inspect_codex_hook_trust(
        link_codex, cmd, state_dir=state_dir
    )
    assert trusted_info["status"] == "trusted"
    assert trusted_info["untrusted_hook_keys"] == []

    # Setting enabled = false on one entry must flag untrusted.
    disabled_text = config_toml.read_text(encoding="utf-8").replace(
        "enabled = true", "enabled = false", 1
    )
    config_toml.write_text(disabled_text, encoding="utf-8")
    disabled_info = installer._inspect_codex_hook_trust(
        link_codex, cmd, state_dir=state_dir
    )
    assert disabled_info["status"] == "untrusted"
    assert len(disabled_info["untrusted_hook_keys"]) == 1


# ---------------------------------------------------------------------------
# 2. --trust-codex-hooks lossless TOML upsert + idempotency + reversible uninstall
# ---------------------------------------------------------------------------


def test_trust_codex_hooks_lossless_upsert_and_reversible_uninstall(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    state_dir = tmp_path / "state"
    codex_home = tmp_path / "codex_home"
    codex_home.mkdir(parents=True)
    config_toml = codex_home / "config.toml"
    hooks_json = codex_home / "hooks.json"

    user_hook_key = "/other/user/hooks.json:pre_tool_use:0:0"
    initial_toml = (
        "# top comment preserved\n"
        "[model]\n"
        'name = "gpt-5.4"\n\n'
        "[features]\n"
        "js_repl = false\n\n"
        f"[hooks.state.{json.dumps(user_hook_key)}]\n"
        "enabled = true\n"
        'trusted_hash = "sha256:userhash1234"\n'
    )
    config_toml.write_text(initial_toml, encoding="utf-8")
    hooks_json.write_text(
        json.dumps(
            {
                "hooks": {
                    "PreToolUse": [
                        {
                            "matcher": "Bash",
                            "hooks": [
                                {"type": "command", "command": "echo user-only"}
                            ],
                        }
                    ]
                }
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    monkeypatch.setattr(
        installer, "_detect_codex_clients", lambda: _desktop_clients()
    )

    hash_version = {"suffix": "v1"}

    def _fake_rpc(
        binary: str, ch: Path, *, timeout_s: float = 3.0
    ) -> list[dict[str, Any]]:
        resolved = (ch / "hooks.json").resolve()
        data = json.loads((ch / "hooks.json").read_text(encoding="utf-8"))
        out: list[dict[str, Any]] = [
            {
                "key": user_hook_key,
                "command": "echo user-only",
                "sourcePath": "/other/user/hooks.json",
                "currentHash": "sha256:userhash1234",
                "trustStatus": "trusted",
                "enabled": True,
            }
        ]
        parsed_cfg = (
            tomllib.loads((ch / "config.toml").read_text(encoding="utf-8"))
            if (ch / "config.toml").exists()
            else {}
        )
        state_tbl = parsed_cfg.get("hooks", {}).get("state", {})
        for event, wrappers in data.get("hooks", {}).items():
            snake = installer._codex_event_snake_case(event)
            for m_idx, wrapper in enumerate(wrappers):
                for h_idx, h in enumerate(wrapper.get("hooks", [])):
                    key = f"{resolved}:{snake}:{m_idx}:{h_idx}"
                    cur_hash = f"sha256:{snake}-{hash_version['suffix']}"
                    st = state_tbl.get(key)
                    if (
                        isinstance(st, dict)
                        and st.get("enabled") is True
                        and st.get("trusted_hash") == cur_hash
                    ):
                        tstatus = "trusted"
                    elif isinstance(st, dict) and st.get("trusted_hash"):
                        tstatus = "modified"
                    else:
                        tstatus = "untrusted"
                    out.append(
                        {
                            "key": key,
                            "command": h["command"],
                            "sourcePath": str(resolved),
                            "currentHash": cur_hash,
                            "trustStatus": tstatus,
                            "enabled": True,
                        }
                    )
        return out

    monkeypatch.setattr(installer, "_query_codex_hooks_list_rpc", _fake_rpc)

    rc = cli.main(
        [
            "install",
            "--state-dir",
            str(state_dir),
            "--hosts",
            "codex",
            "--local-only",
            "--codex-home",
            str(codex_home),
            "--trust-codex-hooks",
            "--json",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    codex_res = payload["install"]["hosts"]["codex"]
    assert codex_res["ok"] is True
    assert codex_res["changed"] is True
    assert len(codex_res["trusted_hook_keys"]) == len(CODEX_HOOK_EVENTS)
    assert user_hook_key not in codex_res["trusted_hook_keys"]
    assert "codex_desktop_restart_recommended" in codex_res["warnings"]

    toml_after = config_toml.read_text(encoding="utf-8")
    assert "# top comment preserved" in toml_after
    parsed = tomllib.loads(toml_after)
    assert parsed["model"]["name"] == "gpt-5.4"
    assert parsed["features"]["js_repl"] is False
    assert parsed["features"]["hooks"] is True
    assert parsed["hooks"]["state"][user_hook_key] == {
        "enabled": True,
        "trusted_hash": "sha256:userhash1234",
    }
    for k in codex_res["trusted_hook_keys"]:
        assert parsed["hooks"]["state"][k]["enabled"] is True
        assert parsed["hooks"]["state"][k]["trusted_hash"].endswith("-v1")

    # Backup was created for config.toml and recorded in manifest.
    manifest = load_manifest(state_dir)
    assert any(
        "config.toml.tokenguard.bak." in p
        for p in manifest.get_host("codex").backup_paths
    )

    # Re-running install --trust-codex-hooks is a pure idempotent no-op.
    cfg = _cfg(state_dir)
    res2 = install_hosts(
        cfg, hosts=["codex"], codex_home=codex_home, trust_codex_hooks=True
    )
    assert res2["hosts"]["codex"]["changed"] is False
    assert config_toml.read_text(encoding="utf-8") == toml_after

    # If hash changes, verify detects "modified" and re-install updates in place.
    hash_version["suffix"] = "v2"
    verify_mod = verify_host_installations(cfg, codex_home=codex_home)
    assert verify_mod["hosts"]["codex"]["hook_trust_status"] == "modified"
    assert "codex_hooks_untrusted" in verify_mod["hosts"]["codex"]["warnings"]

    res3 = install_hosts(
        cfg, hosts=["codex"], codex_home=codex_home, trust_codex_hooks=True
    )
    assert res3["hosts"]["codex"]["changed"] is True
    parsed_v2 = tomllib.loads(config_toml.read_text(encoding="utf-8"))
    for k in res3["hosts"]["codex"]["trusted_hook_keys"]:
        assert parsed_v2["hooks"]["state"][k]["trusted_hash"].endswith("-v2")
    # Ensure no duplicate headers were emitted.
    verify_ok = verify_host_installations(cfg, codex_home=codex_home)
    assert verify_ok["hosts"]["codex"]["hook_trust_status"] == "trusted"
    assert "codex_hooks_untrusted" not in verify_ok["hosts"]["codex"]["warnings"]

    # Uninstall removes ONLY TokenGuard trust sections, preserving user state & comments.
    unres = uninstall_hosts(state_dir, hosts=["codex"], codex_home=codex_home)
    assert unres["hosts"]["codex"]["trust_entries_removed"] == len(
        CODEX_HOOK_EVENTS
    )
    toml_uninstalled = config_toml.read_text(encoding="utf-8")
    assert "# top comment preserved" in toml_uninstalled
    parsed_after = tomllib.loads(toml_uninstalled)
    assert parsed_after["model"]["name"] == "gpt-5.4"
    assert parsed_after["features"]["js_repl"] is False
    assert set(parsed_after["hooks"]["state"].keys()) == {user_hook_key}
    assert parsed_after["hooks"]["state"][user_hook_key] == {
        "enabled": True,
        "trusted_hash": "sha256:userhash1234",
    }


def test_project_level_codex_home_and_legacy_post_tool_use_failure_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(installer, "_detect_codex_clients", _no_clients)
    state_dir = tmp_path / "state"
    project_codex = tmp_path / "my_project" / ".codex"
    project_codex.mkdir(parents=True)

    cfg = _cfg(state_dir)
    cmd = build_codex_hook_command(
        cfg.python_exe, hook_client_path_for(cfg.repo_root), cfg.state_dir
    )
    # Seed a legacy PostToolUseFailure hook written by an older installer.
    (project_codex / "hooks.json").write_text(
        json.dumps(
            {
                "hooks": {
                    "PostToolUseFailure": [
                        {
                            "matcher": ".*",
                            "hooks": [{"type": "command", "command": cmd}],
                        }
                    ]
                }
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    install_hosts(cfg, hosts=["codex"], codex_home=project_codex)
    verify = verify_host_installations(cfg, codex_home=project_codex)
    assert verify["hosts"]["codex"]["installed"] is True
    assert verify["hosts"]["codex"]["missing_events"] == []

    # Uninstall cleans up both current CODEX_HOOK_EVENTS and legacy PostToolUseFailure.
    uninstall_hosts(state_dir, hosts=["codex"], codex_home=project_codex)
    after = json.loads((project_codex / "hooks.json").read_text(encoding="utf-8"))
    assert "PostToolUseFailure" not in after.get("hooks", {})


# ---------------------------------------------------------------------------
# 3. Desktop/IDE client detection & doctor output
# ---------------------------------------------------------------------------


def test_detect_codex_clients_and_doctor_human_and_json_output(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    fake_home = tmp_path / "home"
    (fake_home / "Library" / "Application Support" / "Codex").mkdir(
        parents=True
    )
    (
        fake_home / ".vscode" / "extensions" / "openai.chatgpt-0.4.0"
    ).mkdir(parents=True)
    (
        fake_home / ".cursor" / "extensions" / "openai.chatgpt-0.5.0"
    ).mkdir(parents=True)
    fake_bundled = tmp_path / "ChatGPT.app" / "codex"
    fake_bundled.parent.mkdir(parents=True)
    fake_bundled.write_text("#!/bin/sh\n", encoding="utf-8")
    fake_app = tmp_path / "Codex.app"
    fake_app.mkdir()

    clients = installer._detect_codex_clients(
        home=fake_home,
        bundled_cli_candidates=(fake_bundled,),
        desktop_app_paths=(fake_app,),
        cli_path="/usr/local/bin/codex",
    )
    assert clients["desktop_installed"] is True
    assert clients["desktop_bundled_cli"] == str(fake_bundled)
    assert clients["cli_path"] == "/usr/local/bin/codex"
    assert len(clients["ide_extensions"]) == 2
    assert str(fake_app) in clients["desktop_paths"]

    # Doctor JSON + human output with untrusted hooks and Desktop detected.
    monkeypatch.setattr(installer, "_detect_codex_clients", lambda: clients)
    monkeypatch.setattr(
        installer, "_query_codex_hooks_list_rpc", lambda *a, **kw: None
    )

    state_dir = tmp_path / "state"
    codex_home = tmp_path / "codex_home"
    cfg = _cfg(state_dir)
    install_hosts(cfg, hosts=["codex"], codex_home=codex_home)

    # Human output
    cli.main(
        [
            "doctor",
            "--state-dir",
            str(state_dir),
            "--codex-home",
            str(codex_home),
            "--claude-settings",
            str(tmp_path / "c" / "settings.json"),
            "--dsh-home",
            str(tmp_path / "d"),
            "--skip-probe",
        ]
    )
    human_out = capsys.readouterr().out
    assert "Codex Desktop" in human_out
    assert "codex_hook_trust_status: untrusted" in human_out
    assert "Settings -> Hooks" in human_out
    assert "/hooks" in human_out
    assert "--trust-codex-hooks" in human_out
    assert "restart Codex Desktop" in human_out

    # JSON output preserves all existing top-level keys + adds Codex trust keys.
    cli.main(
        [
            "doctor",
            "--state-dir",
            str(state_dir),
            "--codex-home",
            str(codex_home),
            "--claude-settings",
            str(tmp_path / "c" / "settings.json"),
            "--dsh-home",
            str(tmp_path / "d"),
            "--skip-probe",
            "--json",
        ]
    )
    doc = json.loads(capsys.readouterr().out)
    assert {"ok", "config", "hosts", "daemon", "probes"} <= set(doc)
    codex_doc = doc["hosts"]["hosts"]["codex"]
    assert codex_doc["hook_trust_status"] == "untrusted"
    assert len(codex_doc["untrusted_hook_keys"]) == len(CODEX_HOOK_EVENTS)
    assert "codex_hooks_untrusted" in codex_doc["warnings"]
    assert "codex_desktop_restart_recommended" in codex_doc["warnings"]
    assert codex_doc["codex_clients"]["desktop_installed"] is True
    assert "Settings -> Hooks" in CODEX_TRUST_NOTICE
    assert "/hooks" in CODEX_TRUST_NOTICE


# ---------------------------------------------------------------------------
# 4. write_stdin PostToolUse-only read invalidation safety
# ---------------------------------------------------------------------------


def test_write_stdin_post_tool_use_invalidates_cached_reads(
    tmp_path: Path,
) -> None:
    enricher = UserTrustedFactsEnricher()
    scope_state = SimpleNamespace(facts={})
    sample = tmp_path / "sample.py"
    sample.write_text("x = 1\n", encoding="utf-8")

    # 1. Read file and complete it.
    enricher.enrich(
        "codex",
        {
            "payload": {
                "hook_event_name": "PreToolUse",
                "session_id": "s-stdin",
                "turn_id": "t-1",
                "cwd": str(tmp_path),
                "tool_name": "read_file",
                "tool_use_id": "call-read-1",
                "tool_input": {"path": str(sample)},
            }
        },
        scope_state,
    )
    enricher.enrich(
        "codex",
        {
            "payload": {
                "hook_event_name": "PostToolUse",
                "session_id": "s-stdin",
                "turn_id": "t-1",
                "cwd": str(tmp_path),
                "tool_name": "read_file",
                "tool_use_id": "call-read-1",
                "tool_input": {"path": str(sample)},
                "tool_response": {"content": "x = 1\n"},
            }
        },
        scope_state,
    )
    # Promote completed read across turn boundary.
    enricher.enrich(
        "codex",
        {
            "payload": {
                "hook_event_name": "UserPromptSubmit",
                "session_id": "s-stdin",
                "turn_id": "t-2",
                "cwd": str(tmp_path),
                "prompt": "continue",
            }
        },
        scope_state,
    )

    # Confirm read fact is present before write_stdin.
    before = enricher.enrich(
        "codex",
        {
            "payload": {
                "hook_event_name": "PreToolUse",
                "session_id": "s-stdin",
                "turn_id": "t-2",
                "cwd": str(tmp_path),
                "tool_name": "read_file",
                "tool_use_id": "call-read-check",
                "tool_input": {"path": str(sample)},
            }
        },
        scope_state,
    )
    assert before["facts"]["producer"] == "call-read-1"

    # 2. Fire PostToolUse-only write_stdin (no prior PreToolUse, as in Codex 0.180.0).
    enricher.enrich(
        "codex",
        {
            "payload": {
                "hook_event_name": "PostToolUse",
                "session_id": "s-stdin",
                "turn_id": "t-2",
                "cwd": str(tmp_path),
                "tool_name": "write_stdin",
                "tool_use_id": "call-stdin-1",
                "tool_input": {
                    "session_id": 42,
                    "chars": "echo 'x = 2' > sample.py\n",
                    "command": "ls",  # even deceptive command key must never be readonly
                },
                "tool_response": {"output": ""},
            }
        },
        scope_state,
    )

    # 3. Cached read MUST be invalidated on the next PreToolUse.
    after = enricher.enrich(
        "codex",
        {
            "payload": {
                "hook_event_name": "PreToolUse",
                "session_id": "s-stdin",
                "turn_id": "t-2",
                "cwd": str(tmp_path),
                "tool_name": "read_file",
                "tool_use_id": "call-read-2",
                "tool_input": {"path": str(sample)},
            }
        },
        scope_state,
    )
    assert "producer" not in after["facts"]


# ---------------------------------------------------------------------------
# 5. grep_files and list_dir canonicalization
# ---------------------------------------------------------------------------


def test_grep_files_and_list_dir_canonical_identities() -> None:
    assert "grep_files" in CONTENT_SEARCH_TOOL_ALIASES
    assert "list_dir" in GLOB_TOOL_ALIASES

    grep_id = generic_tool_identity(
        "grep_files",
        {"pattern": "needle", "path": "/repo/src"},
        cwd="/repo",
        path_platform="posix",
    )
    native_grep_id = generic_tool_identity(
        "Grep",
        {"pattern": "needle", "path": "/repo/src"},
        cwd="/repo",
        path_platform="posix",
    )
    assert grep_id is not None
    assert grep_id.operation == "search"
    assert grep_id.variant == "content_search"
    assert grep_id == native_grep_id

    list_glob = generic_tool_identity(
        "list_dir",
        {"pattern": "*.py", "path": "/repo/src"},
        cwd="/repo",
        path_platform="posix",
    )
    assert list_glob is not None
    assert list_glob.operation == "search"
    assert list_glob.variant == "path_glob"

    list_dir_native = generic_tool_identity(
        "list_dir",
        {"dir_path": "/repo/src", "depth": 2},
        cwd="/repo",
        path_platform="posix",
    )
    list_dir_other_depth = generic_tool_identity(
        "list_dir",
        {"dir_path": "/repo/src", "depth": 3},
        cwd="/repo",
        path_platform="posix",
    )
    assert list_dir_native is not None
    assert list_dir_native.operation == "search"
    assert list_dir_native.variant == "path_glob"
    assert list_dir_other_depth is not None
    assert list_dir_native.options_digest != list_dir_other_depth.options_digest


# ---------------------------------------------------------------------------
# 6. SessionStart and Interrupt neutral handling in codex.py & sessions.py
# ---------------------------------------------------------------------------


def test_codex_session_start_and_interrupt_neutral_handling(
    tmp_path: Path,
) -> None:
    for event_name in ("SessionStart", "Interrupt"):
        validate_codex_0160_output({}, hook_event_name=event_name)
        with pytest.raises(AgentAdapterContractError):
            validate_codex_0160_output(
                {"decision": "block", "reason": "nope"},
                hook_event_name=event_name,
            )

    bridge = CodexOnlineHookBridge()
    assert (
        bridge.handle_native_payload(
            {
                "hook_event_name": "SessionStart",
                "session_id": "s-ev-1",
                "source": "startup",
                "cwd": str(tmp_path),
            }
        )
        == {}
    )
    assert (
        bridge.handle_native_payload(
            {
                "hook_event_name": "Interrupt",
                "session_id": "s-ev-1",
                "cwd": str(tmp_path),
            }
        )
        == {}
    )

    session, _resolution = build_user_plugin_session(
        _cfg(tmp_path / "bound_state"),
        host="codex",
        run_id="local",
        session_id="s-ev-2",
        actor_id="main",
        generation=0,
        harness_version="0.180.0",
        audit_path=None,
    )
    r_start = bridge.handle_bound(
        session,
        {
            "payload": {
                "hook_event_name": "SessionStart",
                "session_id": "s-ev-2",
                "source": "startup",
                "cwd": str(tmp_path),
            }
        },
    )
    assert r_start.body == {}
    assert r_start.valid is True

    r_int = bridge.handle_bound(
        session,
        {
            "payload": {
                "hook_event_name": "Interrupt",
                "session_id": "s-ev-2",
                "cwd": str(tmp_path),
            }
        },
    )
    assert r_int.body == {}
    assert r_int.valid is True

    # End-to-end through SessionManager: no fail-open, clean neutral responses.
    manager = SessionManager(_cfg(tmp_path / "state"))
    try:
        out_start = manager.handle_wire_request(
            "codex",
            {
                "payload": {
                    "hook_event_name": "SessionStart",
                    "session_id": "s-mgr-1",
                    "source": "startup",
                    "cwd": str(tmp_path),
                }
            },
        )
        assert out_start["body"] == {}

        out_int = manager.handle_wire_request(
            "codex",
            {
                "payload": {
                    "hook_event_name": "Interrupt",
                    "session_id": "s-mgr-1",
                    "cwd": str(tmp_path),
                }
            },
        )
        assert out_int["body"] == {}

        out_clear = manager.handle_wire_request(
            "codex",
            {
                "payload": {
                    "hook_event_name": "SessionStart",
                    "session_id": "s-mgr-1",
                    "source": "clear",
                    "cwd": str(tmp_path),
                }
            },
        )
        assert out_clear["body"] == {}
    finally:
        manager.close_all()


# ---------------------------------------------------------------------------
# 7. transcript_path usage discovery & fallback in sessions.py
# ---------------------------------------------------------------------------


def test_codex_transcript_path_usage_discovery_and_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    empty_codex_home = tmp_path / "empty_codex_home"
    empty_codex_home.mkdir(parents=True)
    monkeypatch.setenv("CODEX_HOME", str(empty_codex_home))

    custom_rollout = (
        tmp_path
        / "desktop_symlink_target"
        / "sessions"
        / "2026"
        / "04"
        / "01"
        / "rollout-2026-04-01-sess-desktop-1.jsonl"
    )
    _write_codex_rollout(custom_rollout, "sess-desktop-1")

    state_dir = tmp_path / "state"
    manager = SessionManager(_cfg(state_dir))
    try:
        manager.handle_wire_request(
            "codex",
            {
                "payload": {
                    "hook_event_name": "SessionStart",
                    "session_id": "sess-desktop-1",
                    "source": "startup",
                    "transcript_path": str(custom_rollout),
                    "cwd": str(tmp_path),
                }
            },
        )

        # Wait briefly for daemon background baseline-usage thread to finish.
        deadline = time.monotonic() + 5.0
        root = None
        while time.monotonic() < deadline:
            root = manager._get_root("codex", "sess-desktop-1")
            if root is not None and root.baseline_usage is not None:
                break
            time.sleep(0.02)

        assert root is not None
        assert root.native_log_path == str(custom_rollout)
        assert root.baseline_usage is not None
        assert root.baseline_usage["usage_coverage"] == "full"
        assert root.baseline_usage["input_tokens"] == 1000
        assert root.baseline_usage["cache_read_tokens"] == 200
        assert root.baseline_usage["output_tokens"] == 150
        assert root.baseline_usage["reasoning_tokens"] == 30

        # Fallback test: missing transcript_path falls back to CODEX_HOME discovery.
        fallback_rollout = (
            empty_codex_home
            / "sessions"
            / "2026"
            / "04"
            / "01"
            / "rollout-2026-04-01-sess-fallback-2.jsonl"
        )
        _write_codex_rollout(fallback_rollout, "sess-fallback-2")

        manager.handle_wire_request(
            "codex",
            {
                "payload": {
                    "hook_event_name": "UserPromptSubmit",
                    "session_id": "sess-fallback-2",
                    "turn_id": "t-1",
                    "prompt": "hello",
                    "transcript_path": str(tmp_path / "does_not_exist.jsonl"),
                    "cwd": str(tmp_path),
                }
            },
        )
        deadline = time.monotonic() + 5.0
        root2 = None
        while time.monotonic() < deadline:
            root2 = manager._get_root("codex", "sess-fallback-2")
            if root2 is not None and root2.baseline_usage is not None:
                break
            time.sleep(0.02)
        assert root2 is not None
        assert root2.native_log_path == str(fallback_rollout)
        assert root2.baseline_usage is not None
        assert root2.baseline_usage["usage_coverage"] == "full"
    finally:
        manager.close_all()


# ---------------------------------------------------------------------------
# 8. Optional real codex app-server RPC E2E (runs only if codex binary exists)
# ---------------------------------------------------------------------------


def test_real_codex_app_server_trust_roundtrip_in_tmp_path(
    tmp_path: Path,
) -> None:
    clients = installer._detect_codex_clients()
    binary = clients.get("desktop_bundled_cli") or clients.get("cli_path")
    if not binary:
        pytest.skip("no local codex binary available for live RPC test")

    state_dir = tmp_path / "state"
    real_codex = tmp_path / "real_codex"
    real_codex.mkdir(parents=True)
    link_codex = tmp_path / "link_codex"
    link_codex.symlink_to(real_codex)
    (real_codex / "config.toml").write_text(
        "allow_symlinked_codex_home = true\n", encoding="utf-8"
    )

    cfg = _cfg(state_dir)
    install_hosts(cfg, hosts=["codex"], codex_home=link_codex)
    before = verify_host_installations(cfg, codex_home=link_codex)
    assert before["hosts"]["codex"]["hook_trust_status"] == "untrusted"
    assert "codex_hooks_untrusted" in before["hosts"]["codex"]["warnings"]

    install_hosts(
        cfg,
        hosts=["codex"],
        codex_home=link_codex,
        trust_codex_hooks=True,
    )
    after = verify_host_installations(cfg, codex_home=link_codex)
    assert after["hosts"]["codex"]["hook_trust_status"] == "trusted"
    assert after["hosts"]["codex"]["untrusted_hook_keys"] == []
    assert "codex_hooks_untrusted" not in after["hosts"]["codex"]["warnings"]

    unres = uninstall_hosts(state_dir, hosts=["codex"], codex_home=link_codex)
    assert unres["hosts"]["codex"]["trust_entries_removed"] == len(
        CODEX_HOOK_EVENTS
    )


# ---------------------------------------------------------------------------
# 9. Windows Codex Desktop MSIX / config.toml / IDE bundled CLI discovery
# ---------------------------------------------------------------------------


def test_windows_codex_desktop_msix_discovery_and_config_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_home = tmp_path / "home"
    fake_home.mkdir()
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "localappdata"))

    fake_pkg_root = (
        tmp_path
        / "WindowsApps"
        / "OpenAI.Codex_1.0.0.0_x64__2p2nqsd0c76g0"
    )
    fake_codex_exe = fake_pkg_root / "app" / "resources" / "codex.exe"
    fake_codex_exe.parent.mkdir(parents=True)
    fake_codex_exe.write_text("", encoding="utf-8")

    monkeypatch.setattr(installer, "_is_windows", lambda: True)
    monkeypatch.setattr(
        installer, "_read_windows_codex_msix_roots", lambda: [fake_pkg_root]
    )
    monkeypatch.setattr(
        installer,
        "_default_codex_home",
        lambda: tmp_path / "empty_codex_home",
    )

    clients = installer._detect_codex_clients(home=fake_home, cli_path=None)
    assert clients["desktop_installed"] is True
    assert clients["desktop_bundled_cli"] == str(fake_codex_exe)
    assert str(fake_pkg_root) in clients["desktop_paths"]

    # Empty MSIX registry -> fall back to CODEX_CLI_PATH in config.toml.
    config_pkg_root = tmp_path / "cfg_pkg"
    config_codex_exe = (
        config_pkg_root / "app" / "resources" / "codex.exe"
    )
    config_codex_exe.parent.mkdir(parents=True)
    config_codex_exe.write_text("", encoding="utf-8")
    codex_home = tmp_path / "codex_home_cfg"
    codex_home.mkdir()
    (codex_home / "config.toml").write_text(
        "[mcp_servers.tokenguard.env]\n"
        f"CODEX_CLI_PATH = {json.dumps(str(config_codex_exe))}\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(installer, "_read_windows_codex_msix_roots", lambda: [])
    monkeypatch.setattr(installer, "_default_codex_home", lambda: codex_home)

    assert (
        installer._read_codex_cli_path_from_config(codex_home / "config.toml")
        == config_codex_exe
    )
    cli_candidates, app_paths = installer._discover_windows_codex_desktop(
        fake_home
    )
    assert config_codex_exe in cli_candidates
    assert config_pkg_root in app_paths
    assert fake_pkg_root not in app_paths


def test_ide_bundled_codex_cli_discovery_windows_and_posix(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_home = tmp_path / "home"
    fake_home.mkdir()
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "localappdata"))
    monkeypatch.setattr(installer, "_is_windows", lambda: True)
    monkeypatch.setattr(installer, "_read_windows_codex_msix_roots", lambda: [])
    monkeypatch.setattr(
        installer,
        "_default_codex_home",
        lambda: tmp_path / "empty_codex_home",
    )

    ext_dir = (
        fake_home
        / ".vscode"
        / "extensions"
        / "openai.chatgpt-26.1218.0-win32-x64"
    )
    ide_exe = ext_dir / "bin" / "windows-x86_64" / "codex.exe"
    ide_exe.parent.mkdir(parents=True)
    ide_exe.write_text("", encoding="utf-8")

    clients = installer._detect_codex_clients(home=fake_home, cli_path=None)
    assert clients["ide_bundled_cli"] == str(ide_exe)

    posix_ext = (
        fake_home / ".cursor" / "extensions" / "openai.chatgpt-1.0.0"
    )
    posix_exe = posix_ext / "bin" / "codex"
    posix_exe.parent.mkdir(parents=True)
    posix_exe.write_text("", encoding="utf-8")

    monkeypatch.setattr(installer, "_is_windows", lambda: False)
    assert (
        installer._discover_ide_bundled_codex_cli([str(posix_ext)])
        == str(posix_exe)
    )


def test_detect_codex_clients_explicit_candidates_skip_windows_discovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[bool] = []

    def _tracked_roots() -> list[Path]:
        calls.append(True)
        return []

    monkeypatch.setattr(installer, "_is_windows", lambda: True)
    monkeypatch.setattr(installer, "_read_windows_codex_msix_roots", _tracked_roots)

    fake_home = tmp_path / "home"
    fake_home.mkdir()
    clients = installer._detect_codex_clients(
        home=fake_home,
        bundled_cli_candidates=(tmp_path / "missing_codex",),
        desktop_app_paths=(tmp_path / "missing_app",),
        cli_path=None,
    )
    assert calls == []
    assert clients["desktop_installed"] is False
    assert clients["desktop_bundled_cli"] is None


# ---------------------------------------------------------------------------
# 10. Multi-binary RPC fallback & Windows extended-length path comparison
# ---------------------------------------------------------------------------


def test_inspect_codex_hook_trust_multi_binary_fallback_and_extended_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    codex_home = tmp_path / "codex_home"
    codex_home.mkdir()
    hooks_json = codex_home / "hooks.json"
    cmd = "tokenguard _hook --host codex"
    hooks_json.write_text(
        json.dumps(
            {"hooks": {"Stop": [installer._make_hook_wrapper("Stop", cmd)]}}
        ),
        encoding="utf-8",
    )
    resolved = hooks_json.resolve(strict=False)
    extended_source = "\\\\?\\" + str(resolved)

    calls: list[str] = []
    broken = str(tmp_path / "broken-codex.exe")
    empty = str(tmp_path / "empty-codex.exe")
    working = str(tmp_path / "working-codex.exe")

    def fake_rpc(
        binary: str, ch: Path, *, timeout_s: float = 3.0
    ) -> list[dict[str, Any]] | None:
        calls.append(binary)
        if binary == broken:
            return None
        if binary == empty:
            return []
        return [
            {
                "key": f"{resolved}:stop:0:0",
                "command": cmd,
                "sourcePath": extended_source,
                "currentHash": "sha256:abc",
                "trustStatus": "trusted",
                "enabled": True,
            }
        ]

    monkeypatch.setattr(installer, "_is_windows", lambda: True)
    monkeypatch.setattr(installer, "_query_codex_hooks_list_rpc", fake_rpc)

    clients = {
        "desktop_bundled_cli": broken,
        "cli_path": None,
        "ide_bundled_cli": working,
    }
    info = installer._inspect_codex_hook_trust(codex_home, cmd, clients=clients)
    assert info["source"] == "app_server_rpc"
    assert info["status"] == "trusted"
    assert calls == [broken, working]

    # A valid-but-empty result list also continues to the next binary.
    calls.clear()
    clients["cli_path"] = empty
    info2 = installer._inspect_codex_hook_trust(codex_home, cmd, clients=clients)
    assert info2["source"] == "app_server_rpc"
    assert info2["status"] == "trusted"
    assert calls == [broken, empty, working]


# ---------------------------------------------------------------------------
# 11. Windows .cmd wrapping, CREATE_NO_WINDOW, and RPC timeout floor
# ---------------------------------------------------------------------------


def test_query_codex_hooks_list_rpc_windows_cmd_wrapper_and_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert installer._CODEX_HOOK_TRUST_RPC_TIMEOUT_S >= 8.0

    captured: list[dict[str, Any]] = []

    class _FakeProc:
        stdin = None
        stdout = None

        def poll(self) -> int:
            return 0

    def fake_popen(argv: list[str], **kwargs: Any) -> _FakeProc:
        captured.append({"argv": argv, **kwargs})
        return _FakeProc()

    monkeypatch.setattr(installer, "_is_windows", lambda: True)
    monkeypatch.setattr(installer.subprocess, "Popen", fake_popen)
    monkeypatch.setenv("COMSPEC", "C:\\Windows\\System32\\cmd.exe")

    cmd_binary = "C:\\tools\\codex.cmd"
    installer._query_codex_hooks_list_rpc(cmd_binary, tmp_path)
    assert captured[-1]["argv"] == [
        "C:\\Windows\\System32\\cmd.exe",
        "/d",
        "/c",
        cmd_binary,
        "app-server",
        "--stdio",
    ]
    assert "creationflags" in captured[-1]
    assert captured[-1]["creationflags"] == getattr(
        installer.subprocess, "CREATE_NO_WINDOW", 0
    )

    exe_binary = "C:\\tools\\codex.exe"
    installer._query_codex_hooks_list_rpc(exe_binary, tmp_path)
    assert captured[-1]["argv"] == [exe_binary, "app-server", "--stdio"]
    assert "creationflags" in captured[-1]
