"""Tests for TokenGuard credential handling, model, timeouts, hook client, installer, and packaging."""

from __future__ import annotations

import importlib.util
import json
import os
import re
import stat
import struct
import subprocess
import sys
import threading
import tomllib
from multiprocessing.connection import Client, Listener
from pathlib import Path
from typing import Any

import pytest

from src.engine.detection.redundancy.online_runtime import build_stage25_policy
from src.harness.user_plugin import config as plugin_config
from src.harness.user_plugin import hook_client, installer, policy

REPO_ROOT = Path(__file__).resolve().parents[2]
HOOK_CLIENT_PATH = (
    REPO_ROOT / "src" / "harness" / "user_plugin" / "hook_client.py"
)


def _load_root_config() -> Any:
    spec = importlib.util.spec_from_file_location(
        "_test_track_c_root_config", REPO_ROOT / "config.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------------------
# 1. Env-only credentials and semantic config
# ---------------------------------------------------------------------------


def test_no_embedded_deepseek_key() -> None:
    assert plugin_config.DEFAULT_BUILTIN_API_KEY == ""
    for name in ("config.py", "src/harness/user_plugin/config.py"):
        source = (REPO_ROOT / name).read_text(encoding="utf-8")
        if re.search(r"\bsk-[a-zA-Z0-9_-]{24,}\b", source):
            pytest.fail(f"{name} contains a key-like literal", pytrace=False)


def test_root_config_reads_deepseek_key_from_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    monkeypatch.delenv("ANALYSIS_API_KEY", raising=False)
    monkeypatch.delenv("ACTIVE_LLM", raising=False)

    cfg = _load_root_config()
    assert cfg.LLM_PROVIDERS["deepseek"]["api_key"] == ""
    assert cfg.LLM_PROVIDERS["deepseek"]["model"] == "deepseek-chat"
    assert cfg.ANALYSIS_API_KEY == ""

    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-fake-provider-key")
    cfg = _load_root_config()
    assert cfg.LLM_PROVIDERS["deepseek"]["api_key"] == "test-fake-provider-key"
    assert cfg.ANALYSIS_API_KEY == "test-fake-provider-key"

    monkeypatch.setenv("ANALYSIS_API_KEY", "test-fake-analysis-key")
    assert _load_root_config().ANALYSIS_API_KEY == "test-fake-analysis-key"
    monkeypatch.setenv("ANALYSIS_API_KEY", "")
    assert _load_root_config().ANALYSIS_API_KEY == ""


def test_user_plugin_defaults_model_and_timeout_alignment() -> None:
    assert plugin_config.DEFAULT_PRESET == "W1-MATURE-V30"
    assert policy.FULL_PRESET == "W1-MATURE-V30"
    assert policy.LOCAL_ONLY_PRESET == "RQ5-V30-LOCAL"
    assert plugin_config.DEFAULT_SEMANTIC_MODEL == "deepseek-chat"
    assert plugin_config.DEFAULT_SEMANTIC_TIMEOUT_MS == 6000
    assert plugin_config.DEFAULT_HOOK_TIMEOUT_MS == 7000
    assert hook_client.DEFAULT_HOOK_TIMEOUT_MS == 7000
    assert (
        plugin_config.DEFAULT_HOOK_TIMEOUT_MS
        > plugin_config.DEFAULT_SEMANTIC_TIMEOUT_MS
    )

    cfg = plugin_config.PluginConfig()
    assert cfg.preset == "W1-MATURE-V30"
    assert cfg.semantic_model == "deepseek-chat"
    assert cfg.hook_timeout_ms == 7000
    assert cfg.semantic.backend == "auto"
    assert cfg.semantic.allow_host_native is True
    assert cfg.semantic.allow_host_env_credentials is True
    assert cfg.semantic.model_tier == "cheap"
    assert cfg.semantic.first_write_ban_wait_ms == 1500
    assert cfg.semantic.job_timeout_ms == 4500
    assert cfg.semantic.hosts == {
        "claude": {"model": "haiku"},
        "codex": {"model": "auto-cheap"},
        "dsh": {"model": "deepseek-flash"},
        "antigravity": {"model": "auto-cheap"},
        "cursor": {"model": "auto-cheap"},
    }
    hosts = ("claude", "codex", "dsh", "antigravity", "cursor")
    assert plugin_config.SUPPORTED_HOSTS == plugin_config.ALL_SUPPORTED_HOSTS == hosts
    assert plugin_config.PluginConfig(hosts_enabled=hosts).hosts_enabled == hosts


def test_api_key_precedence_without_builtin_key() -> None:
    cfg = plugin_config.PluginConfig()
    env = {"TOKENGUARD_ALLOW_BUILTIN_KEY_IN_TESTS": "1"}
    assert plugin_config._builtin_key_enabled(env) is False
    assert plugin_config.resolve_api_key(cfg, env) is None
    assert plugin_config.effective_semantic_mode(cfg, env) == "local_only"

    env = {"DEEPSEEK_API_KEY": "test-fake-env-key"}
    assert plugin_config.resolve_api_key(cfg, env) == "test-fake-env-key"
    cfg_inline = plugin_config.PluginConfig(api_key="test-fake-inline-key")
    assert plugin_config.resolve_api_key(cfg_inline, env) == "test-fake-inline-key"


def test_config_migrates_v1_without_persisting_inline_keys(tmp_path: Path) -> None:
    inline = "test-fake-inline-key"
    with pytest.warns(UserWarning, match="api_key_env"):
        cfg = plugin_config.PluginConfig.from_dict(
            {"schema_version": 1, "api_key": inline, "state_dir": str(tmp_path)}
        )

    assert plugin_config.resolve_api_key(cfg, {}) == inline
    assert cfg.to_dict().get("api_key") is None
    assert cfg.to_redacted_dict()["api_key"] == plugin_config.REDACTED_VALUE
    written = plugin_config.save_config(cfg)
    text = written.read_text(encoding="utf-8")
    assert inline not in text
    data = json.loads(text)
    assert data["schema_version"] == 2
    assert data["semantic"]["allow_host_native"] is True
    assert plugin_config.load_config(tmp_path).api_key is None


def test_v2_semantic_config_roundtrip(tmp_path: Path) -> None:
    fallback = {
        "provider": "openai",
        "protocol": "responses",
        "base_url": "https://api.openai.com/v1",
        "api_key_env": "TOKENGUARD_JUDGE_KEY",
        "model": "test-model",
    }
    cfg = plugin_config.PluginConfig.from_dict(
        {
            "schema_version": 2,
            "api_key": "test-fake-v2-inline-key",
            "semantic": {
                "backend": "custom",
                "first_write_ban_wait_ms": 0,
                "api_fallback": {**fallback, "api_key": "test-fake-fallback-key"},
                "hosts": {"cursor": {"model": "test-cursor-model"}},
            },
        }
    )
    assert cfg.api_key is None
    assert cfg.semantic.first_write_ban_wait_ms == 0
    assert cfg.semantic.hosts["cursor"] == {"model": "test-cursor-model"}
    assert cfg.semantic.hosts["claude"] == {"model": "haiku"}
    assert cfg.semantic.api_fallback == fallback
    # A frozen dataclass still contains mutable dictionaries.
    assert cfg.semantic.api_fallback is not None
    cfg.semantic.api_fallback["api_key"] = "test-fake-mutated-key"
    cfg.semantic.hosts["cursor"]["api_key"] = "test-fake-host-key"
    assert cfg.to_redacted_dict()["semantic"]["api_fallback"] == fallback
    written = plugin_config.save_config(cfg, path=tmp_path / "v2.json")
    semantic = json.loads(written.read_text(encoding="utf-8"))["semantic"]
    assert semantic["api_fallback"] == fallback
    assert semantic["hosts"]["cursor"] == {"model": "test-cursor-model"}
    assert plugin_config.load_config(path=written).semantic.api_fallback == fallback


@pytest.mark.parametrize(
    ("semantic", "field"),
    [
        ({"backend": "unknown"}, "backend"),
        ({"first_write_ban_wait_ms": -1}, "first_write_ban_wait_ms"),
        ({"first_write_ban_wait_ms": False}, "first_write_ban_wait_ms"),
        ({"max_global_inflight": 0}, "max_global_inflight"),
        ({"allow_host_native": "true"}, "allow_host_native"),
        ({"hosts": {"cursor": []}}, "hosts"),
        ({"api_fallback": {"base_url": "https://user:fake@example.test"}}, "base_url"),
    ],
)
def test_v2_semantic_config_rejects_invalid_fields(
    semantic: dict[str, Any], field: str
) -> None:
    with pytest.raises(plugin_config.ConfigError, match=field):
        plugin_config.PluginConfig.from_dict({"schema_version": 2, "semantic": semantic})


def test_host_aware_semantic_mode() -> None:
    cfg = plugin_config.PluginConfig(semantic_mode_preference="full")
    assert plugin_config.effective_semantic_mode(cfg, {}) == "local_only"
    assert plugin_config.resolve_semantic_backend_mode(cfg, {}, "cursor") == "full"
    assert plugin_config.effective_semantic_mode(cfg, {}, host="cursor") == "full"

    disabled = plugin_config.PluginConfig(
        semantic=plugin_config.SemanticConfig(allow_host_native=False)
    )
    assert not plugin_config.has_semantic_backend_configured(disabled, {}, "claude")
    env = {"ANTHROPIC_API_KEY": "test-fake-anthropic-key"}
    assert plugin_config.resolve_host_env_api_key(cfg, env, "claude") == env["ANTHROPIC_API_KEY"]
    assert plugin_config.resolve_host_env_api_key(cfg, env, "codex") is None
    no_host_env = plugin_config.PluginConfig(
        semantic=plugin_config.SemanticConfig(allow_host_env_credentials=False)
    )
    assert plugin_config.resolve_host_env_api_key(no_host_env, env, "claude") is None
    assert plugin_config.has_semantic_backend_configured(no_host_env, env, "claude")

    local = plugin_config.PluginConfig(
        api_key="test-fake-unused-key",
        semantic=plugin_config.SemanticConfig(backend="local_only"),
    )
    assert plugin_config.effective_semantic_mode(local, env) == "local_only"
    assert plugin_config.resolve_semantic_backend_mode(local, env, "claude") == "local_only"

    custom = plugin_config.PluginConfig(
        semantic=plugin_config.SemanticConfig(
            backend="custom",
            api_fallback={
                "provider": "openai",
                "protocol": "responses",
                "base_url": "https://api.openai.com/v1",
                "api_key_env": "CUSTOM_JUDGE_KEY",
                "model": "test-model",
            },
        )
    )
    assert not plugin_config.has_semantic_backend_configured(custom, env, "claude")
    assert plugin_config.has_semantic_backend_configured(
        custom, {"CUSTOM_JUDGE_KEY": "test-fake-custom-key"}, "claude"
    )
    env = {"DEEPSEEK_API_KEY": "test-fake-deepseek-key"}
    assert plugin_config.resolve_semantic_backend_mode(disabled, env, "dsh") == "full"
    assert plugin_config.resolve_semantic_backend_mode(disabled, env, "cursor") == "local_only"


# ---------------------------------------------------------------------------
# 2. Policy V30 auto-upgrade and OpenAI chat transport
# ---------------------------------------------------------------------------


def test_policy_auto_upgrades_to_v30_when_available(
    tmp_path: Path,
) -> None:
    cfg = plugin_config.PluginConfig(
        state_dir=str(tmp_path / "state"),
        api_key="sk-test-policy",
    )

    # Default preset is W1-MATURE-V30 and resolves cleanly in full mode.
    res_v30 = policy.resolve_policy(cfg, environ={})
    assert res_v30.requested_preset == policy.FULL_PRESET == policy.V30_PRESET
    assert res_v30.effective_preset == policy.V30_PRESET
    assert res_v30.policy_config.stage25_variant == policy.V30_PRESET
    assert res_v30.policy_config.intent_model == "deepseek-chat"
    assert res_v30.policy_config.f6_semantic_model == "deepseek-chat"

    # Explicit W1-MATURE-V29 still resolves cleanly to V29 / RQ5-V29-LOCAL.
    cfg_v29_full = plugin_config.PluginConfig(
        state_dir=str(tmp_path / "state_v29_full"),
        preset="W1-MATURE-V29",
        api_key="sk-test-policy",
    )
    res_v29_full = policy.resolve_policy(cfg_v29_full, environ={})
    assert res_v29_full.effective_preset == policy.V29_PRESET
    assert res_v29_full.policy_config.stage25_variant == policy.V29_PRESET

    cfg_v29_local = plugin_config.PluginConfig(
        state_dir=str(tmp_path / "state_v29_local"),
        preset="W1-MATURE-V29",
        semantic_mode_preference="local_only",
    )
    res_v29_local = policy.resolve_policy(cfg_v29_local, environ={})
    assert res_v29_local.effective_preset == policy.LOCAL_ONLY_V29_PRESET
    assert (
        res_v29_local.policy_config.stage25_variant
        == policy.LOCAL_ONLY_V29_PRESET
    )


@pytest.mark.parametrize(
    "v30_error",
    [
        ValueError("invalid_stage25_variant"),
        KeyError(policy.V30_PRESET),
    ],
)
def test_policy_falls_back_to_v29_when_v30_unavailable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    v30_error: Exception,
) -> None:
    cfg = plugin_config.PluginConfig(
        state_dir=str(tmp_path / "state"),
        api_key="sk-test-policy",
    )

    def _build_without_v30(variant: str) -> Any:
        if variant == policy.V30_PRESET:
            raise v30_error
        return build_stage25_policy(variant)

    monkeypatch.setattr(policy, "build_stage25_policy", _build_without_v30)
    res_v29 = policy.resolve_policy(cfg, environ={})
    assert res_v29.effective_preset == policy.V29_PRESET
    assert res_v29.policy_config.stage25_variant == policy.V29_PRESET
    assert res_v29.policy_config.intent_model == "deepseek-chat"
    assert res_v29.policy_config.f6_semantic_model == "deepseek-chat"


def test_openai_chat_transport_uses_deepseek_chat_and_env_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, Any] = {}

    class _FakeResponse:
        def __enter__(self) -> "_FakeResponse":
            return self

        def __exit__(self, *_exc: object) -> None:
            return None

        def read(self) -> bytes:
            return json.dumps({"choices": []}).encode("utf-8")

    def _fake_urlopen(request: Any, timeout: float = 0.0) -> _FakeResponse:
        captured["url"] = request.full_url
        captured["headers"] = dict(request.header_items())
        captured["body"] = json.loads(request.data.decode("utf-8"))
        captured["timeout"] = timeout
        return _FakeResponse()

    monkeypatch.setattr(policy.urllib.request, "urlopen", _fake_urlopen)

    env_key = "test-fake-deepseek-key"
    api_key = plugin_config.resolve_api_key(
        plugin_config.PluginConfig(), {"DEEPSEEK_API_KEY": env_key}
    )
    assert api_key == env_key
    transport = policy._make_openai_chat_transport(
        "https://api.deepseek.com",
        "deepseek-chat",
        api_key=api_key,
    )
    out = transport(
        "https://ignored.example/v1/chat/completions",
        {"model": "stale-model", "messages": [{"role": "user", "content": "hi"}]},
        {},
        5.0,
    )
    assert out == {"choices": []}
    assert captured["url"] == "https://api.deepseek.com/v1/chat/completions"
    assert captured["body"]["model"] == "deepseek-chat"
    headers_lower = {k.lower(): v for k, v in captured["headers"].items()}
    assert headers_lower["authorization"] == f"Bearer {env_key}"
    assert headers_lower["content-type"] == "application/json"


# ---------------------------------------------------------------------------
# 3. hook_client: Codex Stop unique event_id, subagent_id/agent, fail_open 0600
# ---------------------------------------------------------------------------


class _CapturePipeServer:
    def __init__(self, address: str) -> None:
        self.address = address
        self.family = "AF_PIPE" if os.name == "nt" else "AF_UNIX"
        self.received: list[dict[str, Any]] = []
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._listener = Listener(self.address, family=self.family)
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def __enter__(self) -> "_CapturePipeServer":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                conn = self._listener.accept()
            except Exception:
                return
            if self._stop.is_set():
                try:
                    conn.close()
                except Exception:
                    pass
                return
            try:
                frame = conn.recv_bytes()
                length = struct.unpack(">I", frame[:4])[0]
                req = json.loads(frame[4 : 4 + length].decode("utf-8"))
                with self._lock:
                    self.received.append(req)
                body = json.dumps({"seq": 1, "body": {}}).encode("utf-8")
                conn.send_bytes(struct.pack(">I", len(body)) + body)
            except Exception:
                pass
            finally:
                try:
                    conn.close()
                except Exception:
                    pass

    def close(self) -> None:
        self._stop.set()
        try:
            wake = Client(self.address, family=self.family)
            wake.close()
        except Exception:
            pass
        try:
            self._listener.close()
        except Exception:
            pass
        self._thread.join(timeout=2.0)


def _run_hook(
    state_dir: Path, payload: dict[str, Any], host: str = "codex"
) -> subprocess.CompletedProcess[bytes]:
    env = dict(os.environ)
    env.pop("RQ4_RUN_ID", None)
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
        timeout=15.0,
    )


def test_codex_stop_unique_event_ids_and_subagent_extraction(
    tmp_path: Path,
) -> None:
    state_dir = tmp_path / "state"
    state_dir.mkdir(parents=True)
    pipe_addr = plugin_config.compute_pipe_address(state_dir)
    (state_dir / plugin_config.CONFIG_FILENAME).write_text(
        json.dumps(
            {
                "schema_version": 1,
                "state_dir": str(state_dir.resolve()),
                "mode": "active",
                "hosts_enabled": ["claude", "codex"],
                "pipe_name": pipe_addr,
            }
        ),
        encoding="utf-8",
    )

    stop_1 = {
        "hook_event_name": "Stop",
        "session_id": "s-stop-dedup",
        "last_assistant_message": "Turn 1 finished",
    }
    stop_2 = {
        "hook_event_name": "Stop",
        "session_id": "s-stop-dedup",
        "last_assistant_message": "Turn 2 finished",
    }
    subagent_event = {
        "hook_event_name": "Stop",
        "session_id": "s-stop-dedup",
        "subagent_id": "sub-worker-42",
        "last_assistant_message": "Subagent finished",
    }
    agent_dict_event = {
        "hook_event_name": "Stop",
        "session_id": "s-stop-dedup",
        "agent": {"id": "agent-nested-7"},
        "last_assistant_message": "Nested agent finished",
    }

    with _CapturePipeServer(pipe_addr) as server:
        for payload in (stop_1, stop_2, stop_1, subagent_event, agent_dict_event):
            proc = _run_hook(state_dir, payload, host="codex")
            assert proc.returncode == 0
            assert json.loads(proc.stdout.decode("utf-8")) == {}
        received = list(server.received)

    assert len(received) == 5
    ev1, ev2, ev1_dup, ev_sub, ev_nested = [r["event"] for r in received]
    # Distinct Stop payloads produce distinct event_ids (no collision).
    assert ev1["event_id"] != ev2["event_id"]
    assert ev1["event_id"].startswith("codex:s-stop-dedup:Stop:")
    assert not ev1["event_id"].endswith(":")
    # Identical payload stays deterministic for true retry dedup.
    assert ev1["event_id"] == ev1_dup["event_id"]
    # subagent_id and agent dict are extracted into actor and scoped in event_id.
    assert ev_sub["actor"] == "sub-worker-42"
    assert ev_sub["event_id"].startswith(
        "codex:s-stop-dedup:sub-worker-42:Stop:"
    )
    assert ev_nested["actor"] == "agent-nested-7"
    assert ev_nested["event_id"].startswith(
        "codex:s-stop-dedup:agent-nested-7:Stop:"
    )


def test_fail_open_log_permissions_0600_on_posix(tmp_path: Path) -> None:
    state_dir = tmp_path / "state"
    state_dir.mkdir(parents=True)
    hook_client._record_fail_open(
        state_dir,
        host="codex",
        reason="daemon_offline",
        latency_ms=1.2,
    )
    log_path = state_dir / hook_client.FAIL_OPEN_LOG_FILENAME
    assert log_path.is_file()
    if os.name != "nt":
        assert stat.S_IMODE(log_path.stat().st_mode) == 0o600


# ---------------------------------------------------------------------------
# 4. Installer: PostCompact, PostToolUseFailure, and Windows command quoting
# ---------------------------------------------------------------------------


def test_installer_registers_post_compact_and_post_tool_use_failure(
    tmp_path: Path,
) -> None:
    assert "PostCompact" in installer.HOOK_EVENTS
    assert "PostToolUseFailure" in installer.HOOK_EVENTS
    assert "PostToolUseFailure" in installer.MATCHER_EVENTS
    assert "PostCompact" not in installer.MATCHER_EVENTS

    state_dir = tmp_path / "state"
    claude_settings = tmp_path / "claude" / "settings.json"
    codex_home = tmp_path / "codex"
    cfg = plugin_config.PluginConfig(
        state_dir=str(state_dir),
        semantic_mode_preference="local_only",
    )

    report = installer.install_hosts(
        cfg,
        hosts=["claude", "codex"],
        claude_settings_path=claude_settings,
        codex_home=codex_home,
    )
    assert report["ok"] is True

    claude_data = json.loads(claude_settings.read_text(encoding="utf-8"))
    codex_data = json.loads(
        (codex_home / "hooks.json").read_text(encoding="utf-8")
    )
    assert "PostCompact" in claude_data["hooks"]
    assert "PostToolUseFailure" in claude_data["hooks"]
    assert "PostCompact" in codex_data["hooks"]
    assert claude_data["hooks"]["PostToolUseFailure"][0]["matcher"] == ".*"
    assert "matcher" not in claude_data["hooks"]["PostCompact"][0]
    assert "matcher" not in codex_data["hooks"]["PostCompact"][0]

    verify = installer.verify_host_installations(
        cfg,
        claude_settings_path=claude_settings,
        codex_home=codex_home,
        dsh_home=tmp_path / "dsh",
    )
    assert verify["hosts"]["claude"]["installed"] is True
    assert verify["hosts"]["codex"]["installed"] is True

    uninstall = installer.uninstall_hosts(
        state_dir,
        hosts=["claude", "codex"],
        claude_settings_path=claude_settings,
        codex_home=codex_home,
    )
    assert uninstall["ok"] is True
    assert uninstall["claude"]["removed"] == 10
    assert uninstall["claude"]["warnings"] == []
    assert uninstall["codex"]["removed"] == 6
    assert uninstall["codex"]["warnings"] == []
    assert json.loads(claude_settings.read_text(encoding="utf-8")) == {}
    assert (
        json.loads((codex_home / "hooks.json").read_text(encoding="utf-8"))
        == {}
    )


def test_installer_splits_claude_and_codex_events_without_leakage(
    tmp_path: Path,
) -> None:
    assert installer.COMMON_HOOK_EVENTS == (
        "PreToolUse",
        "PostToolUse",
        "PostToolUseFailure",
        "UserPromptSubmit",
        "PostCompact",
        "Stop",
    )
    assert installer.CLAUDE_LIFECYCLE_HOOK_EVENTS == (
        "SubagentStart",
        "SubagentStop",
        "TeammateIdle",
        "TaskCompleted",
    )
    assert installer.CLAUDE_HOOK_EVENTS == (
        installer.COMMON_HOOK_EVENTS + installer.CLAUDE_LIFECYCLE_HOOK_EVENTS
    )
    assert len(installer.CLAUDE_HOOK_EVENTS) == 10
    assert installer.CODEX_HOOK_EVENTS == (
        "PreToolUse",
        "PostToolUse",
        "UserPromptSubmit",
        "PostCompact",
        "SessionStart",
        "Stop",
    )
    assert len(installer.CODEX_HOOK_EVENTS) == 6
    assert set(installer.CODEX_HOOK_EVENTS).isdisjoint(
        installer.CLAUDE_LIFECYCLE_HOOK_EVENTS
    )
    assert "PostToolUseFailure" not in installer.CODEX_HOOK_EVENTS
    assert installer.HOOK_EVENTS == installer.COMMON_HOOK_EVENTS

    state_dir = tmp_path / "state"
    claude_settings = tmp_path / "claude" / "settings.json"
    codex_home = tmp_path / "codex"
    cfg = plugin_config.PluginConfig(
        state_dir=str(state_dir),
        semantic_mode_preference="local_only",
    )

    report = installer.install_hosts(
        cfg,
        hosts=["claude", "codex"],
        claude_settings_path=claude_settings,
        codex_home=codex_home,
    )
    assert report["ok"] is True
    assert report["claude"]["events"] == list(installer.CLAUDE_HOOK_EVENTS)
    assert report["codex"]["events"] == list(installer.CODEX_HOOK_EVENTS)

    claude_data = json.loads(claude_settings.read_text(encoding="utf-8"))
    codex_data = json.loads(
        (codex_home / "hooks.json").read_text(encoding="utf-8")
    )

    # Claude registers all 10 events; lifecycle events omit matcher (especially
    # TeammateIdle and TaskCompleted per official Claude Code hook docs).
    assert set(claude_data["hooks"]) == set(installer.CLAUDE_HOOK_EVENTS)
    for event in ("TeammateIdle", "TaskCompleted", "SubagentStart", "SubagentStop"):
        entries = claude_data["hooks"][event]
        assert len(entries) == 1
        assert "matcher" not in entries[0]
        assert set(entries[0]) == {"hooks"}
        assert len(entries[0]["hooks"]) == 1
        assert set(entries[0]["hooks"][0]) == {"type", "command"}
    for event in ("PreToolUse", "PostToolUse", "PostToolUseFailure"):
        assert claude_data["hooks"][event][0]["matcher"] == ".*"

    # Codex registers ONLY the 6 Codex events with zero Claude event leakage.
    assert set(codex_data["hooks"]) == set(installer.CODEX_HOOK_EVENTS)
    for claude_only in installer.CLAUDE_LIFECYCLE_HOOK_EVENTS:
        assert claude_only not in codex_data["hooks"]

    # Manifest records host-specific event sets and ownership flags.
    manifest = plugin_config.load_manifest(state_dir)
    claude_rec = manifest.get_host("claude")
    codex_rec = manifest.get_host("codex")
    assert claude_rec is not None and codex_rec is not None
    assert [e["event"] for e in claude_rec.installed_entries] == list(
        installer.CLAUDE_HOOK_EVENTS
    )
    assert [e["event"] for e in codex_rec.installed_entries] == list(
        installer.CODEX_HOOK_EVENTS
    )
    assert all(e["created_by_tokenguard"] is True for e in claude_rec.installed_entries)
    assert all(e["created_by_tokenguard"] is True for e in codex_rec.installed_entries)

    # Verification checks 10 events on Claude and 6 events on Codex independently.
    verify_ok = installer.verify_host_installations(
        cfg,
        claude_settings_path=claude_settings,
        codex_home=codex_home,
        dsh_home=tmp_path / "dsh",
    )
    assert verify_ok["hosts"]["claude"]["installed"] is True
    assert verify_ok["hosts"]["claude"]["missing_events"] == []
    assert verify_ok["hosts"]["codex"]["installed"] is True
    assert verify_ok["hosts"]["codex"]["missing_events"] == []

    # Removing a Claude-only lifecycle event fails Claude verification only.
    del claude_data["hooks"]["TeammateIdle"]
    claude_settings.write_text(
        json.dumps(claude_data, indent=2) + "\n", encoding="utf-8"
    )
    verify_missing = installer.verify_host_installations(
        cfg,
        claude_settings_path=claude_settings,
        codex_home=codex_home,
        dsh_home=tmp_path / "dsh",
    )
    assert verify_missing["hosts"]["claude"]["installed"] is False
    assert verify_missing["hosts"]["claude"]["missing_events"] == ["TeammateIdle"]
    assert verify_missing["hosts"]["codex"]["installed"] is True
    assert verify_missing["hosts"]["codex"]["missing_events"] == []

    # Re-install repairs Claude without touching Codex.
    repair = installer.install_hosts(
        cfg,
        hosts=["claude", "codex"],
        claude_settings_path=claude_settings,
        codex_home=codex_home,
    )
    assert repair["claude"]["changed"] is True
    assert repair["codex"]["changed"] is False

    # Uninstall cleans both back to empty objects.
    uninstall = installer.uninstall_hosts(
        state_dir,
        hosts=["claude", "codex"],
        claude_settings_path=claude_settings,
        codex_home=codex_home,
    )
    assert uninstall["ok"] is True
    assert json.loads(claude_settings.read_text(encoding="utf-8")) == {}
    assert (
        json.loads((codex_home / "hooks.json").read_text(encoding="utf-8"))
        == {}
    )


def test_installer_uninstall_ownership_round_trip(tmp_path: Path) -> None:
    state_dir = tmp_path / "state"
    claude_settings = tmp_path / "claude" / "settings.json"
    codex_home = tmp_path / "codex"
    codex_hooks = codex_home / "hooks.json"
    cfg = plugin_config.PluginConfig(
        state_dir=str(state_dir),
        semantic_mode_preference="local_only",
    )

    client_path = installer.hook_client_path_for(cfg.repo_root)
    claude_cmd = installer.build_claude_hook_command(
        cfg.python_exe, client_path, cfg.state_dir
    )
    codex_cmd = installer.build_codex_hook_command(
        cfg.python_exe, client_path, cfg.state_dir
    )

    # Pre-populate user configs that ALREADY contain identical commands on some
    # events before TokenGuard is ever installed.
    claude_settings.parent.mkdir(parents=True)
    codex_home.mkdir(parents=True)
    preexisting_claude_pre = [
        {"matcher": ".*", "hooks": [{"type": "command", "command": claude_cmd}]},
        {"matcher": "Bash", "hooks": [{"type": "command", "command": "echo user-pre"}]},
    ]
    preexisting_claude_idle = [
        {"hooks": [{"type": "command", "command": claude_cmd}]}
    ]
    preexisting_custom_event = [
        {"hooks": [{"type": "command", "command": "echo user-custom"}]}
    ]
    claude_settings.write_text(
        json.dumps(
            {
                "theme": "solarized",
                "hooks": {
                    "PreToolUse": preexisting_claude_pre,
                    "TeammateIdle": preexisting_claude_idle,
                    "UserCustomEvent": preexisting_custom_event,
                },
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    preexisting_codex_stop = [
        {"hooks": [{"type": "command", "command": codex_cmd}]}
    ]
    codex_hooks.write_text(
        json.dumps({"hooks": {"Stop": preexisting_codex_stop}}, indent=2) + "\n",
        encoding="utf-8",
    )

    # 1. Initial install.
    install_1 = installer.install_hosts(
        cfg,
        hosts=["claude", "codex"],
        claude_settings_path=claude_settings,
        codex_home=codex_home,
    )
    assert install_1["ok"] is True
    assert install_1["claude"]["changed"] is True
    assert install_1["codex"]["changed"] is True

    manifest_1 = plugin_config.load_manifest(state_dir)
    claude_entries_1 = {
        e["event"]: e for e in manifest_1.get_host("claude").installed_entries
    }
    assert claude_entries_1["PreToolUse"]["created_by_tokenguard"] is False
    assert claude_entries_1["TeammateIdle"]["created_by_tokenguard"] is False
    assert claude_entries_1["PostToolUse"]["created_by_tokenguard"] is True
    assert claude_entries_1["SubagentStart"]["created_by_tokenguard"] is True

    codex_entries_1 = {
        e["event"]: e for e in manifest_1.get_host("codex").installed_entries
    }
    assert codex_entries_1["Stop"]["created_by_tokenguard"] is False
    assert codex_entries_1["PreToolUse"]["created_by_tokenguard"] is True

    # 2. Idempotent reinstall MUST preserve ownership distinctions.
    install_2 = installer.install_hosts(
        cfg,
        hosts=["claude", "codex"],
        claude_settings_path=claude_settings,
        codex_home=codex_home,
    )
    assert install_2["claude"]["changed"] is False
    assert install_2["codex"]["changed"] is False

    manifest_2 = plugin_config.load_manifest(state_dir)
    claude_entries_2 = {
        e["event"]: e for e in manifest_2.get_host("claude").installed_entries
    }
    assert claude_entries_2["PreToolUse"]["created_by_tokenguard"] is False
    assert claude_entries_2["TeammateIdle"]["created_by_tokenguard"] is False
    assert claude_entries_2["PostToolUse"]["created_by_tokenguard"] is True
    assert claude_entries_2["PostToolUse"]["inherited_from_previous"] is True

    codex_entries_2 = {
        e["event"]: e for e in manifest_2.get_host("codex").installed_entries
    }
    assert codex_entries_2["Stop"]["created_by_tokenguard"] is False
    assert codex_entries_2["PreToolUse"]["created_by_tokenguard"] is True
    assert codex_entries_2["PreToolUse"]["inherited_from_previous"] is True

    # 3. User adds new hooks after install (including inside a TokenGuard-created
    # event, inside a TokenGuard-created wrapper, a new event, and a custom-matcher
    # wrapper with the same command).
    claude_after_install = json.loads(claude_settings.read_text(encoding="utf-8"))
    user_added_claude_post = {
        "matcher": "Read",
        "hooks": [{"type": "command", "command": "echo user-added-post"}],
    }
    claude_after_install["hooks"]["PostToolUse"].append(user_added_claude_post)
    modified_claude_start = claude_after_install["hooks"]["SubagentStart"][0]
    modified_claude_start["hooks"].append(
        {"type": "command", "command": "echo user-shared-wrapper"}
    )
    user_added_claude_notif = [
        {"hooks": [{"type": "command", "command": "echo user-notif"}]}
    ]
    claude_after_install["hooks"]["Notification"] = user_added_claude_notif
    claude_settings.write_text(
        json.dumps(claude_after_install, indent=2) + "\n", encoding="utf-8"
    )

    codex_after_install = json.loads(codex_hooks.read_text(encoding="utf-8"))
    user_added_codex_pre = {
        "matcher": "Bash",
        "hooks": [{"type": "command", "command": "echo user-added-codex-pre"}],
    }
    user_added_codex_same_cmd = {
        "matcher": "Read",
        "hooks": [{"type": "command", "command": codex_cmd}],
    }
    codex_after_install["hooks"]["PreToolUse"].append(user_added_codex_pre)
    codex_after_install["hooks"]["PostToolUse"].insert(
        0, user_added_codex_same_cmd
    )
    codex_hooks.write_text(
        json.dumps(codex_after_install, indent=2) + "\n", encoding="utf-8"
    )

    # 4. Uninstall removes exact owned wrappers and preserves the modified wrapper.
    uninstall = installer.uninstall_hosts(
        state_dir,
        hosts=["claude", "codex"],
        claude_settings_path=claude_settings,
        codex_home=codex_home,
    )
    assert uninstall["ok"] is True
    assert uninstall["claude"]["removed"] == 7
    assert uninstall["claude"]["warnings"] == ["manual_review_required:SubagentStart"]
    assert uninstall["codex"]["removed"] == 5
    assert uninstall["codex"]["warnings"] == []

    claude_final = json.loads(claude_settings.read_text(encoding="utf-8"))
    assert claude_final == {
        "theme": "solarized",
        "hooks": {
            "PreToolUse": preexisting_claude_pre,
            "TeammateIdle": preexisting_claude_idle,
            "UserCustomEvent": preexisting_custom_event,
            "PostToolUse": [user_added_claude_post],
            "SubagentStart": [modified_claude_start],
            "Notification": user_added_claude_notif,
        },
    }

    codex_final = json.loads(codex_hooks.read_text(encoding="utf-8"))
    assert codex_final == {
        "hooks": {
            "Stop": preexisting_codex_stop,
            "PreToolUse": [user_added_codex_pre],
            "PostToolUse": [user_added_codex_same_cmd],
        }
    }


def test_installer_upgrade_and_legacy_manifest_uninstall(
    tmp_path: Path,
) -> None:
    state_dir = tmp_path / "state"
    claude_settings = tmp_path / "claude" / "settings.json"
    claude_settings.parent.mkdir(parents=True)
    user_hook = {
        "matcher": "Bash",
        "hooks": [{"type": "command", "command": "echo keep-me"}],
    }
    claude_settings.write_text(
        json.dumps({"hooks": {"PreToolUse": [user_hook]}}, indent=2) + "\n",
        encoding="utf-8",
    )

    cfg_v1 = plugin_config.PluginConfig(
        state_dir=str(state_dir),
        python_exe=str(tmp_path / "py_v1" / "python.exe"),
        semantic_mode_preference="local_only",
    )
    cfg_v2 = plugin_config.PluginConfig(
        state_dir=str(state_dir),
        python_exe=str(tmp_path / "py_v2" / "python.exe"),
        semantic_mode_preference="local_only",
    )

    # Install v1 -> upgrade to v2 -> uninstall removes BOTH v1 and v2 hooks.
    r1 = installer.install_hosts(
        cfg_v1, hosts=["claude"], claude_settings_path=claude_settings
    )
    r2 = installer.install_hosts(
        cfg_v2, hosts=["claude"], claude_settings_path=claude_settings
    )
    assert r1["claude"]["changed"] is True
    assert r2["claude"]["changed"] is True
    assert r1["claude"]["command"] != r2["claude"]["command"]

    u_upgrade = installer.uninstall_hosts(
        state_dir, hosts=["claude"], claude_settings_path=claude_settings
    )
    assert u_upgrade["ok"] is True
    assert json.loads(claude_settings.read_text(encoding="utf-8")) == {
        "hooks": {"PreToolUse": [user_hook]}
    }

    # The legacy manifest lacks explicit ownership and exact wrappers.
    legacy_state = tmp_path / "legacy_state"
    legacy_cmd = "legacy-tokenguard-cmd"
    claude_settings.write_text(
        json.dumps(
            {
                "hooks": {
                    "PreToolUse": [
                        user_hook,
                        {
                            "matcher": ".*",
                            "hooks": [{"type": "command", "command": legacy_cmd}],
                        },
                    ],
                    "Stop": [
                        {"hooks": [{"type": "command", "command": legacy_cmd}]}
                    ],
                }
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    legacy_manifest = plugin_config.InstallManifest()
    legacy_manifest.set_host(
        plugin_config.HostInstallRecord(
            host="claude",
            config_paths=(str(claude_settings),),
            installed_entries=[
                {
                    "event": "PreToolUse",
                    "command": legacy_cmd,
                    "created_event": False,
                    "created_hooks_key": False,
                },
                {
                    "event": "Stop",
                    "command": legacy_cmd,
                    "created_event": True,
                    "created_hooks_key": False,
                },
            ],
            version="1",
        )
    )
    plugin_config.save_manifest(legacy_manifest, legacy_state)
    prior_settings = claude_settings.read_bytes()

    u_legacy = installer.uninstall_hosts(
        legacy_state, hosts=["claude"], claude_settings_path=claude_settings
    )
    assert u_legacy["ok"] is True
    assert u_legacy["claude"]["removed"] == 0
    assert u_legacy["claude"]["changed"] is False
    assert u_legacy["claude"]["warnings"] == [
        "manual_review_required:PreToolUse",
        "manual_review_required:Stop",
    ]
    assert claude_settings.read_bytes() == prior_settings


def test_installer_uninstall_without_manifest_preserves_exact_hooks(
    tmp_path: Path,
) -> None:
    state_dir = tmp_path / "state"
    claude_settings = tmp_path / "claude" / "settings.json"
    codex_home = tmp_path / "codex"
    codex_hooks = codex_home / "hooks.json"
    cfg = plugin_config.PluginConfig(
        state_dir=str(state_dir),
        semantic_mode_preference="local_only",
    )
    install = installer.install_hosts(
        cfg,
        hosts=["claude", "codex"],
        claude_settings_path=claude_settings,
        codex_home=codex_home,
    )
    assert install["ok"] is True
    prior_claude_settings = claude_settings.read_bytes()
    prior_codex_hooks = codex_hooks.read_bytes()
    (state_dir / plugin_config.MANIFEST_FILENAME).unlink()

    uninstall = installer.uninstall_hosts(
        state_dir,
        hosts=["claude", "codex"],
        claude_settings_path=claude_settings,
        codex_home=codex_home,
    )

    assert uninstall["ok"] is True
    for host in ("claude", "codex"):
        assert uninstall[host]["removed"] == 0
        assert uninstall[host]["changed"] is False
        assert uninstall[host]["warnings"] == ["manual_review_required"]
    assert claude_settings.read_bytes() == prior_claude_settings
    assert codex_hooks.read_bytes() == prior_codex_hooks


@pytest.mark.parametrize(
    "case, warnings",
    [
        pytest.param(
            "modified",
            ["dsh_manual_review_required:modified_entry"],
            id="modified-entry",
        ),
        pytest.param(
            "wrong-path",
            ["dsh_manual_review_required:config_path_mismatch"],
            id="config-path-mismatch",
        ),
        pytest.param(
            "duplicate",
            ["dsh_manual_review_required:duplicate_entries"],
            id="duplicate-entries",
        ),
        pytest.param("exact", [], id="single-exact-entry"),
    ],
)
def test_dsh_uninstall_requires_one_exact_owned_entry_at_recorded_path(
    tmp_path: Path, case: str, warnings: list[str]
) -> None:
    state_dir = tmp_path / "state"
    dsh_home = tmp_path / "dsh"
    dsh_home.mkdir()
    config_path = dsh_home / "cordis.patch.yml"
    user_config = b"# keep this comment\n- id: user-plugin\n  name: './user.ts'\n"
    config_path.write_bytes(user_config)
    cfg = plugin_config.PluginConfig(
        state_dir=str(state_dir), semantic_mode_preference="local_only"
    )
    install = installer.install_hosts(cfg, hosts=["dsh"], dsh_home=dsh_home)
    assert install["ok"] is True
    assert install["dsh"]["changed"] is True
    record = plugin_config.load_manifest(state_dir).get_host("dsh")
    assert record is not None
    assert record.config_paths == (str(config_path),)
    assert record.installed_entries == [
        {
            "id": install["dsh"]["plugin_id"],
            "name": install["dsh"]["plugin_entry"],
            "created_by_tokenguard": True,
        }
    ]
    installed_config = config_path.read_bytes()
    owned_block = installed_config.removeprefix(user_config)
    assert owned_block and installed_config == user_config + owned_block
    target = config_path
    if case == "modified":
        target.write_bytes(installed_config + b"      config: {custom: true}\n")
    elif case == "duplicate":
        target.write_bytes(installed_config + owned_block)
    elif case == "wrong-path":
        target = tmp_path / "other-dsh" / config_path.name
        target.parent.mkdir()
        target.write_bytes(installed_config)
    before_uninstall = target.read_bytes()

    uninstall = installer.uninstall_hosts(state_dir, hosts=["dsh"], dsh_home=target.parent)

    assert uninstall["ok"] is True
    assert uninstall["dsh"]["config_path"] == str(target)
    assert uninstall["dsh"]["warnings"] == warnings
    if case == "exact":
        assert uninstall["dsh"]["removed"] == 1
        assert uninstall["dsh"]["changed"] is True
        assert target.read_bytes() == user_config
    else:
        assert uninstall["dsh"]["removed"] == 0
        assert uninstall["dsh"]["changed"] is False
        assert target.read_bytes() == before_uninstall
        if case == "wrong-path":
            assert config_path.read_bytes() == installed_config


def test_installer_windows_hook_command_cmd_vs_powershell_and_win_compat(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(installer, "_is_windows", lambda: True)

    cmd_default = installer.build_codex_hook_command(
        "C:/Program Files/Python311/python.exe",
        "C:/repo/hook_client.py",
        "C:/Users/me/.tokenguard",
    )
    assert not cmd_default.startswith("& ")
    assert '"C:/Program Files/Python311/python.exe"' in cmd_default
    assert cmd_default.startswith("(") and cmd_default.endswith(")")

    cmd_ps = installer.build_codex_hook_command(
        "C:/Program Files/Python311/python.exe",
        "C:/repo/hook_client.py",
        "C:/Users/me/.tokenguard",
        shell="powershell",
    )
    assert cmd_ps.startswith("& 'C:/Program Files/Python311/python.exe'")

    cmd_claude = installer.build_claude_hook_command(
        "C:/Program Files/Python311/python.exe",
        "C:/repo/hook_client.py",
        "C:/Users/me/.tokenguard",
    )
    assert cmd_claude.startswith("'C:/Program Files/Python311/python.exe'")


# ---------------------------------------------------------------------------
# 5. Packaging: pyproject.toml and requirements.txt
# ---------------------------------------------------------------------------


def test_pyproject_toml_and_requirements_txt_validity() -> None:
    pyproject_path = REPO_ROOT / "pyproject.toml"
    assert pyproject_path.is_file()
    data = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))

    assert data["build-system"]["build-backend"] == "setuptools.build_meta"
    project = data["project"]
    assert project["name"] == "tokenguard"
    assert project["requires-python"] == ">=3.11"
    deps = [dep.lower() for dep in project["dependencies"]]
    for pkg in (
        "pyyaml",
        "zstandard",
        "networkx",
        "httpx",
        "sqlalchemy",
        "psutil",
        "pydantic",
    ):
        assert any(dep.startswith(pkg) for dep in deps), f"missing dep {pkg}"
    assert (
        project["scripts"]["tokenguard"] == "src.harness.user_plugin.cli:main"
    )

    root_req = REPO_ROOT / "requirements.txt"
    assert root_req.is_file(), "root requirements.txt must exist for installer fallback"
    root_req_text = root_req.read_text(encoding="utf-8")
    for pkg in ("pyyaml>=6.0", "zstandard>=0.22.0", "sqlalchemy>=2.0.0"):
        assert pkg in root_req_text

    backend_req = REPO_ROOT / "src" / "app" / "backend" / "requirements.txt"
    if backend_req.is_file():
        req_text = backend_req.read_text(encoding="utf-8")
        assert "pyyaml>=6.0" in req_text
        assert "zstandard>=0.22.0" in req_text


def test_v30_active_user_plugin_policy_keeps_a1_observe_only(
    tmp_path: Path,
) -> None:
    from src.engine.detection.redundancy.online_policy import (
        InterventionAction,
    )

    # V30 active in full mode keeps A.1=OBSERVE_ONLY (Robin's locked decision).
    cfg_v30_full = plugin_config.PluginConfig(
        state_dir=str(tmp_path / "state_full"),
        mode="active",
        api_key="sk-test-v30",
    )
    res_v30_full = policy.resolve_policy(cfg_v30_full, environ={})
    assert res_v30_full.effective_preset == policy.V30_PRESET
    assert res_v30_full.policy_config.subtype_actions["A.1"] == (
        InterventionAction.OBSERVE_ONLY
    )

    # V30 active in local_only mode also keeps A.1=OBSERVE_ONLY.
    cfg_v30_local = plugin_config.PluginConfig(
        state_dir=str(tmp_path / "state_local"),
        mode="active",
        semantic_mode_preference="local_only",
    )
    res_v30_local = policy.resolve_policy(cfg_v30_local, environ={})
    assert res_v30_local.effective_preset == policy.LOCAL_ONLY_PRESET
    assert res_v30_local.policy_config.subtype_actions["A.1"] == (
        InterventionAction.OBSERVE_ONLY
    )

    # Normalized explicit V30 preset must not bypass the V30 A.1 guard either.
    cfg_v30_norm = plugin_config.PluginConfig(
        state_dir=str(tmp_path / "state_norm"),
        mode="active",
        preset="w1_mature_v30",
        semantic_mode_preference="local_only",
    )
    res_v30_norm = policy.resolve_policy(cfg_v30_norm, environ={})
    assert res_v30_norm.policy_config.subtype_actions["A.1"] == (
        InterventionAction.OBSERVE_ONLY
    )

    # Observe mode keeps A.1=OBSERVE_ONLY.
    cfg_observe = plugin_config.PluginConfig(
        state_dir=str(tmp_path / "state_obs"),
        mode="observe",
        semantic_mode_preference="local_only",
    )
    res_observe = policy.resolve_policy(cfg_observe, environ={})
    assert res_observe.policy_config.subtype_actions["A.1"] == (
        InterventionAction.OBSERVE_ONLY
    )


def test_historical_v29_active_user_plugin_policy_enables_a1_block_pre(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.engine.detection.redundancy.online_policy import (
        InterventionAction,
    )

    def _build_without_v30(variant: str) -> Any:
        if variant == policy.V30_PRESET:
            raise ValueError("invalid_stage25_variant")
        return build_stage25_policy(variant)

    monkeypatch.setattr(policy, "build_stage25_policy", _build_without_v30)

    cfg_v29_active = plugin_config.PluginConfig(
        state_dir=str(tmp_path / "state_v29_active"),
        mode="active",
        semantic_mode_preference="local_only",
    )
    res_v29_active = policy.resolve_policy(cfg_v29_active, environ={})
    assert res_v29_active.policy_config.subtype_actions["A.1"] == (
        InterventionAction.BLOCK_PRE
    )

    cfg_v29_observe = plugin_config.PluginConfig(
        state_dir=str(tmp_path / "state_v29_observe"),
        mode="observe",
        semantic_mode_preference="local_only",
    )
    res_v29_observe = policy.resolve_policy(cfg_v29_observe, environ={})
    assert res_v29_observe.effective_preset == policy.LOCAL_ONLY_V29_PRESET
    assert res_v29_observe.policy_config.subtype_actions["A.1"] == (
        InterventionAction.OBSERVE_ONLY
    )

    # Explicit preset="W1-MATURE-V29" also enables A.1=BLOCK_PRE when V30 exists.
    monkeypatch.undo()
    cfg_explicit_v29 = plugin_config.PluginConfig(
        state_dir=str(tmp_path / "state_explicit_v29"),
        preset="W1-MATURE-V29",
        mode="active",
        semantic_mode_preference="local_only",
    )
    res_explicit_v29 = policy.resolve_policy(cfg_explicit_v29, environ={})
    assert res_explicit_v29.effective_preset == policy.LOCAL_ONLY_V29_PRESET
    assert res_explicit_v29.resolved_base_preset == policy.V29_PRESET
    assert res_explicit_v29.policy_config.subtype_actions["A.1"] == (
        InterventionAction.BLOCK_PRE
    )
