"""Tests for the TokenGuard user-plugin config and manifest helpers."""

from __future__ import annotations

import json
import os
import stat
import subprocess
import sys
from pathlib import Path

import pytest

from src.harness import native_session
from src.harness.user_plugin import (
    CONFIG_FILENAME,
    DAEMON_INFO_FILENAME,
    DEFAULT_API_BASE_URL,
    DEFAULT_API_KEY_ENV,
    DEFAULT_HOOK_TIMEOUT_MS,
    DEFAULT_HOSTS_ENABLED,
    DEFAULT_PRESET,
    DEFAULT_SEMANTIC_MODEL,
    DEFAULT_SEMANTIC_TIMEOUT_MS,
    FAIL_OPEN_LOG_FILENAME,
    MANIFEST_FILENAME,
    REDACTED_VALUE,
    SCHEMA_VERSION,
    SOCKET_FILENAME,
    ConfigError,
    HostInstallRecord,
    InstallManifest,
    PluginConfig,
    apply_restrictive_permissions,
    atomic_write_json,
    compute_pipe_address,
    config_path,
    daemon_info_path,
    default_state_dir,
    effective_pipe_address,
    effective_semantic_mode,
    fail_open_log_path,
    is_key_missing_for_full,
    is_rq4_managed_env,
    load_config,
    load_manifest,
    manifest_path,
    resolve_api_key,
    resolve_state_dir,
    save_config,
    save_manifest,
)


def test_defaults(tmp_path: Path) -> None:
    cfg = PluginConfig()
    assert cfg.schema_version == SCHEMA_VERSION
    assert cfg.state_dir == str(default_state_dir().resolve(strict=False))
    assert cfg.repo_root == str(Path(__file__).resolve().parents[2])
    assert os.path.isabs(cfg.python_exe)
    assert cfg.mode == "active"
    assert DEFAULT_PRESET == "W1-MATURE-V30"
    assert cfg.preset == DEFAULT_PRESET
    assert cfg.semantic_mode_preference == "auto"
    assert cfg.api_key_env == DEFAULT_API_KEY_ENV
    assert cfg.api_key is None
    assert cfg.api_base_url == DEFAULT_API_BASE_URL
    assert cfg.semantic_model == DEFAULT_SEMANTIC_MODEL
    assert cfg.semantic_timeout_ms == DEFAULT_SEMANTIC_TIMEOUT_MS
    assert cfg.hook_timeout_ms == DEFAULT_HOOK_TIMEOUT_MS
    assert cfg.pipe_name is None
    assert cfg.hosts_enabled == DEFAULT_HOSTS_ENABLED
    assert isinstance(cfg.hosts_enabled, tuple)
    assert cfg.rq5 == {
        "participant_id": None,
        "period": None,
        "sequence": None,
        "task_id": None,
        "redact_logs": True,
        "enrollment_ts": None,
    }
    assert set(cfg.to_dict()) == {
        "schema_version",
        "state_dir",
        "repo_root",
        "python_exe",
        "mode",
        "preset",
        "semantic_mode_preference",
        "api_key_env",
        "api_key",
        "api_base_url",
        "semantic_model",
        "semantic_timeout_ms",
        "hook_timeout_ms",
        "pipe_name",
        "hosts_enabled",
        "rq5",
    }


def test_save_load_roundtrip(tmp_path: Path) -> None:
    state = tmp_path / "state"
    cfg = PluginConfig(
        state_dir=str(state),
        preset="W1-MATURE-V29-测试",
        semantic_model="deepseek-v4-flash",
        hosts_enabled=("claude", "codex"),
        rq5={"participant_id": "P-1", "task_id": "T-9"},
        api_key="secret-key",
        pipe_name="custom-pipe",
    )
    written = save_config(cfg)
    assert written == config_path(resolve_state_dir(state))
    assert written.exists()
    assert not list(state.glob("*.tmp"))
    loaded = load_config(state)
    # P0 security invariant: raw inline api_key is never persisted to disk.
    assert loaded.api_key is None
    assert "secret-key" not in written.read_text(encoding="utf-8")
    assert loaded == PluginConfig(
        state_dir=str(state),
        preset="W1-MATURE-V29-测试",
        semantic_model="deepseek-v4-flash",
        hosts_enabled=("claude", "codex"),
        rq5={"participant_id": "P-1", "task_id": "T-9"},
        api_key=None,
        pipe_name="custom-pipe",
    )
    assert loaded.rq5["redact_logs"] is True
    assert loaded.rq5["participant_id"] == "P-1"
    assert loaded.rq5["task_id"] == "T-9"


def test_load_config_partial_rq5_merges_defaults(tmp_path: Path) -> None:
    state = tmp_path / "state"
    state.mkdir()
    raw = {
        "schema_version": 1,
        "state_dir": str(state),
        "rq5": {"participant_id": "P-2"},
    }
    config_path(state).write_text(json.dumps(raw), encoding="utf-8")
    loaded = load_config(state)
    assert loaded.rq5["participant_id"] == "P-2"
    assert loaded.rq5["redact_logs"] is True
    assert loaded.rq5["task_id"] is None


def test_load_config_missing_returns_defaults(tmp_path: Path) -> None:
    state = tmp_path / "missing"
    cfg = load_config(state)
    assert cfg.state_dir == str(resolve_state_dir(state))
    assert cfg.preset == DEFAULT_PRESET


def test_load_config_path_and_state_dir_overrides(tmp_path: Path) -> None:
    explicit = tmp_path / "alt" / "cfg.json"
    explicit.parent.mkdir(parents=True)
    explicit.write_text(
        json.dumps({"schema_version": 1, "preset": "FROM-FILE"}),
        encoding="utf-8",
    )
    override_state = tmp_path / "override-state"
    loaded = load_config(state_dir=override_state, path=explicit)
    assert loaded.preset == "FROM-FILE"
    assert loaded.state_dir == str(resolve_state_dir(override_state))

    loaded_default = load_config(path=explicit)
    assert loaded_default.state_dir == str(
        explicit.resolve(strict=False).parent
    )

    with_state = tmp_path / "with-state.json"
    with_state.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "state_dir": str(tmp_path / "from-json"),
            }
        ),
        encoding="utf-8",
    )
    loaded_json_state = load_config(
        state_dir=override_state, path=with_state
    )
    assert loaded_json_state.state_dir == str(
        (tmp_path / "from-json").resolve(strict=False)
    )

    target = tmp_path / "custom" / "saved.json"
    cfg = PluginConfig(state_dir=str(tmp_path / "s"), preset="SAVED")
    assert save_config(cfg, path=target) == target
    assert load_config(path=target).preset == "SAVED"


@pytest.mark.parametrize(
    ("payload", "message"),
    [
        (b"{not json", "Failed to read config"),
        (b"\xff\xfe\x00", "Failed to read config"),
        (b"[1, 2, 3]", "must contain a JSON object"),
    ],
)
def test_load_config_corrupt(
    tmp_path: Path, payload: bytes, message: str
) -> None:
    state = tmp_path / "state"
    state.mkdir()
    config_path(state).write_bytes(payload)
    with pytest.raises(ConfigError, match=message):
        load_config(state)


def test_plugin_config_validation() -> None:
    with pytest.raises(ConfigError):
        PluginConfig(schema_version=2)
    with pytest.raises(ConfigError):
        PluginConfig(schema_version=True)
    with pytest.raises(ConfigError):
        PluginConfig(mode="bogus")
    with pytest.raises(ConfigError):
        PluginConfig(semantic_mode_preference="bogus")
    with pytest.raises(ConfigError):
        PluginConfig(semantic_timeout_ms=0)
    with pytest.raises(ConfigError):
        PluginConfig(semantic_timeout_ms=-5)
    with pytest.raises(ConfigError):
        PluginConfig(semantic_timeout_ms=True)
    with pytest.raises(ConfigError):
        PluginConfig(hook_timeout_ms=0)
    with pytest.raises(ConfigError):
        PluginConfig(hook_timeout_ms=False)
    with pytest.raises(ConfigError):
        PluginConfig(hosts_enabled="claude")  # type: ignore[arg-type]
    with pytest.raises(ConfigError):
        PluginConfig(hosts_enabled=("claude", 123))  # type: ignore[arg-type]
    with pytest.raises(ConfigError):
        PluginConfig(rq5=["not", "a", "mapping"])  # type: ignore[arg-type]
    with pytest.raises(ConfigError):
        PluginConfig(preset="   ")
    with pytest.raises(ConfigError):
        PluginConfig(state_dir="")
    with pytest.raises(ConfigError):
        PluginConfig.from_dict({"hosts_enabled": "claude"})
    with pytest.raises(ConfigError):
        PluginConfig.from_dict({"rq5": []})
    with pytest.raises(ConfigError, match="JSON object"):
        PluginConfig.from_dict([])  # type: ignore[arg-type]
    with pytest.raises(ConfigError):
        resolve_state_dir("   ")


def test_hosts_enabled_normalization() -> None:
    cfg = PluginConfig(hosts_enabled=[" claude ", "codex"])  # type: ignore[arg-type]
    assert cfg.hosts_enabled == ("claude", "codex")
    assert isinstance(cfg.to_dict()["hosts_enabled"], list)


def test_resolve_api_key_precedence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("CUSTOM_KEY_ENV", raising=False)
    cfg = PluginConfig(api_key="  inline-key  ")
    assert resolve_api_key(cfg, {"CUSTOM_KEY_ENV": "env-key"}) == "inline-key"
    assert resolve_api_key(
        PluginConfig(api_key=" inline ", api_key_env="CUSTOM_KEY_ENV"),
        {"CUSTOM_KEY_ENV": "env-key"},
    ) == "inline"
    assert resolve_api_key(
        PluginConfig(api_key="   ", api_key_env="CUSTOM_KEY_ENV"),
        {"CUSTOM_KEY_ENV": " env-key "},
    ) == "env-key"
    assert resolve_api_key(
        PluginConfig(api_key_env="CUSTOM_KEY_ENV"),
        {"CUSTOM_KEY_ENV": "env-key"},
    ) == "env-key"
    assert resolve_api_key(
        PluginConfig(api_key_env="CUSTOM_KEY_ENV"), {}
    ) is None
    assert resolve_api_key(
        PluginConfig(api_key_env="CUSTOM_KEY_ENV"),
        {"CUSTOM_KEY_ENV": "   "},
    ) is None
    assert resolve_api_key(
        PluginConfig(api_key=None, api_key_env="MISSING_ENV"), {}
    ) is None
    assert resolve_api_key(
        PluginConfig(api_key="", api_key_env=DEFAULT_API_KEY_ENV),
        {},
    ) is None
    assert resolve_api_key(
        PluginConfig(api_key_env=DEFAULT_API_KEY_ENV),
        {DEFAULT_API_KEY_ENV: "default-env"},
    ) == "default-env"


def test_to_redacted_dict() -> None:
    with_key = PluginConfig(api_key="super-secret")
    redacted = with_key.to_redacted_dict()
    assert redacted["api_key"] == REDACTED_VALUE
    assert "super-secret" not in json.dumps(redacted)
    assert with_key.to_dict()["api_key"] is None
    assert "super-secret" not in json.dumps(with_key.to_dict())

    without_key = PluginConfig()
    assert without_key.to_redacted_dict()["api_key"] is None


@pytest.mark.parametrize(
    ("preference", "has_key", "expected_mode", "missing_for_full"),
    [
        ("auto", True, "full", False),
        ("auto", False, "local_only", False),
        ("full", True, "full", False),
        ("full", False, "local_only", True),
        ("local_only", True, "local_only", False),
        ("local_only", False, "local_only", False),
    ],
)
def test_effective_semantic_mode(
    preference: str,
    has_key: bool,
    expected_mode: str,
    missing_for_full: bool,
) -> None:
    env = {"TEST_KEY": "env-secret"} if has_key else {}
    via_env = PluginConfig(
        semantic_mode_preference=preference, api_key_env="TEST_KEY"
    )
    assert effective_semantic_mode(via_env, env) == expected_mode
    assert is_key_missing_for_full(via_env, env) is missing_for_full

    via_cfg = PluginConfig(
        semantic_mode_preference=preference,
        api_key="inline-secret" if has_key else None,
        api_key_env="TEST_KEY",
    )
    assert effective_semantic_mode(via_cfg, {}) == expected_mode
    assert is_key_missing_for_full(via_cfg, {}) is missing_for_full


def test_pipe_address(tmp_path: Path) -> None:
    state = tmp_path / "state"
    assert compute_pipe_address(state) == native_session.address_for(state)
    assert compute_pipe_address(str(state)) == native_session.address_for(
        state
    )
    cfg = PluginConfig(state_dir=str(state))
    assert effective_pipe_address(cfg) == compute_pipe_address(state)
    custom = PluginConfig(state_dir=str(state), pipe_name="my-pipe")
    assert effective_pipe_address(custom) == "my-pipe"


def test_manifest_roundtrip(tmp_path: Path) -> None:
    state = tmp_path / "state"
    manifest = InstallManifest()
    assert load_manifest(state) == manifest
    record = HostInstallRecord(
        host="claude",
        config_paths=("/a/b.json",),
        backup_paths=["/a/b.json.bak"],
        installed_entries=({"entry": "hook"},),
        version="1.2.3",
    )
    assert isinstance(record.config_paths, tuple)
    assert isinstance(record.backup_paths, tuple)
    assert isinstance(record.installed_entries, list)
    manifest.set_host(record)
    assert manifest.updated_at is not None
    assert manifest.get_host("claude") is record
    written = save_manifest(manifest, state_dir=state)
    assert written == manifest_path(resolve_state_dir(state))
    loaded = load_manifest(state)
    assert loaded.schema_version == SCHEMA_VERSION
    assert loaded.get_host("claude") == record
    assert loaded.updated_at == manifest.updated_at

    assert loaded.remove_host("claude") == record
    assert loaded.get_host("claude") is None
    assert loaded.remove_host("claude") is None

    explicit = tmp_path / "custom" / "manifest.json"
    assert save_manifest(manifest, path=explicit) == explicit
    assert load_manifest(path=explicit) == manifest


def test_manifest_from_dict_defaults_host_key(tmp_path: Path) -> None:
    manifest = InstallManifest.from_dict(
        {"hosts": {"codex": {"config_paths": ["/x"]}}}
    )
    record = manifest.get_host("codex")
    assert record is not None
    assert record.host == "codex"
    assert record.config_paths == ("/x",)


def test_manifest_validation(tmp_path: Path) -> None:
    with pytest.raises(ConfigError):
        InstallManifest.from_dict([])  # type: ignore[arg-type]
    with pytest.raises(ConfigError):
        InstallManifest.from_dict({"hosts": []})
    with pytest.raises(ConfigError, match="does not match"):
        InstallManifest.from_dict(
            {"hosts": {"claude": {"host": "codex"}}}
        )
    with pytest.raises(ConfigError):
        InstallManifest.from_dict({"hosts": {"claude": "bad"}})
    with pytest.raises(ConfigError):
        HostInstallRecord(host="")
    with pytest.raises(ConfigError):
        HostInstallRecord(host="claude", config_paths="/bare")  # type: ignore[arg-type]
    with pytest.raises(ConfigError):
        HostInstallRecord(host="claude", backup_paths=[1])  # type: ignore[list-item]
    with pytest.raises(ConfigError):
        HostInstallRecord(host="claude", installed_entries="bad")  # type: ignore[arg-type]

    state = tmp_path / "state"
    state.mkdir()
    manifest_path(state).write_text("{broken", encoding="utf-8")
    with pytest.raises(ConfigError):
        load_manifest(state)
    manifest_path(state).write_text("[]", encoding="utf-8")
    with pytest.raises(ConfigError):
        load_manifest(state)


def test_is_rq4_managed_env() -> None:
    assert is_rq4_managed_env({}) is False
    assert is_rq4_managed_env({"RQ4_RUN_ID": ""}) is False
    assert is_rq4_managed_env({"RQ4_RUN_ID": "   "}) is False
    assert is_rq4_managed_env({"RQ4_RUN_ID": "run-123"}) is True
    assert is_rq4_managed_env({"RQ4_RUN_ID": None}) is False  # type: ignore[dict-item]


def test_default_state_dir_ignores_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    expected = Path.home() / ".tokenguard"
    monkeypatch.setenv("TOKENGUARD_STATE_DIR", "/somewhere/else")
    monkeypatch.setenv("RQ4_STATE_DIR", "/another/place")
    assert default_state_dir() == expected
    state = Path("/tmp/example-state")
    assert config_path(state) == state / CONFIG_FILENAME
    assert manifest_path(state) == state / MANIFEST_FILENAME
    assert daemon_info_path(state) == state / DAEMON_INFO_FILENAME
    assert fail_open_log_path(state) == state / FAIL_OPEN_LOG_FILENAME
    assert SOCKET_FILENAME == "native_session.sock"


def test_apply_restrictive_permissions(tmp_path: Path) -> None:
    file_path = tmp_path / "data.json"
    file_path.write_text("{}", encoding="utf-8")
    dir_path = tmp_path / "subdir"
    dir_path.mkdir()
    apply_restrictive_permissions(file_path)
    apply_restrictive_permissions(dir_path)
    apply_restrictive_permissions(tmp_path / "does_not_exist")
    if os.name == "nt":
        return
    assert stat.S_IMODE(file_path.stat().st_mode) == 0o600
    assert stat.S_IMODE(dir_path.stat().st_mode) == 0o700


def test_atomic_write_json_failure_preserves_existing(
    tmp_path: Path,
) -> None:
    target = tmp_path / "config.json"
    atomic_write_json(target, {"value": 1})
    with pytest.raises(TypeError):
        atomic_write_json(target, {"bad": object()})
    assert json.loads(target.read_text(encoding="utf-8")) == {"value": 1}
    assert not list(tmp_path.glob("*.tmp"))
    assert not list(tmp_path.glob(".*.tmp"))


def test_pure_stdlib_importability() -> None:
    repo_root = str(Path(__file__).resolve().parents[2])
    code = "\n".join(
        [
            "import sys",
            f"sys.path.insert(0, {json.dumps(repo_root)})",
            "from pathlib import Path",
            "from src.harness.user_plugin import config",
            "assert 'src.harness.native_session' not in sys.modules",
            "assert config.DEFAULT_PRESET == 'W1-MATURE-V30'",
            "assert config.SCHEMA_VERSION == 1",
            "addr = config.compute_pipe_address(Path('.'))",
            "assert addr",
            "print('OK')",
        ]
    )
    result = subprocess.run(
        [sys.executable, "-S", "-I", "-X", "utf8", "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "OK"
