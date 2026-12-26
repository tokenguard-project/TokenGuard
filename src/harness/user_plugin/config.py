"""TokenGuard user-plugin configuration schema and manifest helpers.

This module is intentionally self-contained: it imports only the Python
standard library so it can be loaded by host-side shims under
``python -S -I`` before the rest of the harness is importable.
"""

from __future__ import annotations

import hashlib
import json
import os
import posixpath
import stat
import sys
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass, field, fields
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

SCHEMA_VERSION: int = 1
DEFAULT_PRESET: str = "W1-MATURE-V30"
DEFAULT_API_KEY_ENV: str = "DEEPSEEK_API_KEY"
DEFAULT_API_BASE_URL: str = "https://api.deepseek.com"
DEFAULT_BUILTIN_API_KEY: str = ""
DEFAULT_SEMANTIC_MODEL: str = "deepseek-chat"
DEFAULT_SEMANTIC_TIMEOUT_MS: int = 6000
DEFAULT_HOOK_TIMEOUT_MS: int = 7000
DEFAULT_HOSTS_ENABLED: tuple[str, ...] = ("claude", "codex", "dsh")
VALID_MODES: tuple[str, ...] = ("active", "observe", "off")
VALID_SEMANTIC_MODES: tuple[str, ...] = ("auto", "full", "local_only")
REDACTED_VALUE: str = "***REDACTED***"
CONFIG_FILENAME: str = "plugin_config.json"
MANIFEST_FILENAME: str = "install_manifest.json"
DAEMON_INFO_FILENAME: str = "daemon_info.json"
FAIL_OPEN_LOG_FILENAME: str = "fail_open.log"
SOCKET_FILENAME: str = "native_session.sock"
_POSIX_MAX_SOCKET_BYTES: int = 96


class ConfigError(ValueError):
    """Raised when a config or manifest payload is invalid."""


def _default_repo_root() -> str:
    if getattr(sys, "frozen", False):
        exe_dir = Path(sys.executable).resolve(strict=False).parent
        if exe_dir.name.lower() == "bin":
            return str(exe_dir.parent)
        return str(exe_dir)
    return str(Path(__file__).resolve().parents[3])


def _default_python_exe() -> str:
    if getattr(sys, "frozen", False):
        return str(Path(sys.executable).resolve(strict=False))
    return os.path.abspath(os.path.expanduser(sys.executable))


def is_frozen_binary_exe(exe_path: str | Path | None) -> bool:
    """Return True when *exe_path* points to a frozen TokenGuard binary."""
    if exe_path is None:
        return False
    raw = str(exe_path).strip()
    if not raw:
        return False
    candidate = Path(raw).expanduser()
    try:
        resolved = candidate.resolve(strict=False)
    except OSError:
        resolved = candidate
    if getattr(sys, "frozen", False):
        try:
            if resolved == Path(sys.executable).resolve(strict=False):
                return True
        except OSError:
            pass
    if resolved.stem.lower() in {"tokenguard", "tokenguard-cli"}:
        try:
            if (resolved.parent / "_internal").is_dir():
                return True
        except OSError:
            pass
    return False


def infer_bundle_root_for_exe(exe_path: str | Path | None) -> str | None:
    """Return the sourceless bundle root for a frozen binary, or None."""
    if not is_frozen_binary_exe(exe_path):
        return None
    assert exe_path is not None
    resolved = Path(str(exe_path).strip()).expanduser().resolve(strict=False)
    exe_dir = resolved.parent
    if exe_dir.name.lower() == "bin":
        return str(exe_dir.parent)
    return str(exe_dir)


def _default_rq5() -> dict[str, Any]:
    return {
        "participant_id": None,
        "period": None,
        "sequence": None,
        "task_id": None,
        "redact_logs": True,
        "enrollment_ts": None,
    }


def _normalize_abs_dir(value: str | Path, field_name: str) -> str:
    if not isinstance(value, (str, Path)) or not str(value).strip():
        raise ConfigError(f"{field_name} must be a non-empty path")
    return str(Path(value).expanduser().resolve(strict=False))


def _normalize_abs_exe(value: str | Path) -> str:
    if not isinstance(value, (str, Path)) or not str(value).strip():
        raise ConfigError("python_exe must be a non-empty path")
    return os.path.abspath(os.path.expanduser(str(value)))


def _require_non_empty_str(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"{field_name} must be a non-empty string")
    return value.strip()


def _require_positive_int(value: Any, field_name: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ConfigError(f"{field_name} must be a positive integer")
    return value


def _normalize_optional_str(value: Any, field_name: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise ConfigError(f"{field_name} must be a string or null")
    stripped = value.strip()
    return stripped or None


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def default_state_dir() -> Path:
    return Path.home() / ".tokenguard"


def resolve_state_dir(state_dir: str | Path | None = None) -> Path:
    if state_dir is None:
        return default_state_dir().resolve(strict=False)
    if isinstance(state_dir, str):
        if not state_dir.strip():
            raise ConfigError("state_dir must be a non-empty string")
    elif not isinstance(state_dir, Path):
        raise ConfigError("state_dir must be a string or Path")
    return Path(state_dir).expanduser().resolve(strict=False)


def config_path(state_dir: Path | str) -> Path:
    return Path(state_dir) / CONFIG_FILENAME


def manifest_path(state_dir: Path | str) -> Path:
    return Path(state_dir) / MANIFEST_FILENAME


def daemon_info_path(state_dir: Path | str) -> Path:
    return Path(state_dir) / DAEMON_INFO_FILENAME


def fail_open_log_path(state_dir: Path | str) -> Path:
    return Path(state_dir) / FAIL_OPEN_LOG_FILENAME


def compute_pipe_address(
    state_dir: Path | str,
    *,
    platform_name: str | None = None,
) -> str:
    plat = os.name if platform_name is None else platform_name
    if plat == "nt":
        digest = hashlib.sha256(
            str(Path(state_dir).resolve()).encode("utf-8")
        ).hexdigest()[:24]
        return rf"\\.\pipe\rq4-native-{digest}"
    if platform_name is not None and platform_name != os.name:
        resolved_str = posixpath.normpath(str(state_dir))
        candidate = posixpath.join(resolved_str, SOCKET_FILENAME)
        if len(candidate.encode("utf-8")) <= _POSIX_MAX_SOCKET_BYTES:
            return candidate
        digest = hashlib.sha256(
            resolved_str.encode("utf-8")
        ).hexdigest()[:24]
        return posixpath.join("/tmp", f"rq4-{digest}.sock")
    root = Path(state_dir)
    root.mkdir(parents=True, exist_ok=True)
    resolved = root.resolve(strict=False)
    candidate = str(resolved / SOCKET_FILENAME)
    if len(candidate.encode("utf-8")) <= _POSIX_MAX_SOCKET_BYTES:
        return candidate
    digest = hashlib.sha256(str(resolved).encode("utf-8")).hexdigest()[:24]
    return f"/tmp/rq4-{digest}.sock"


def is_rq4_managed_env(environ: Mapping[str, str] | None = None) -> bool:
    env = os.environ if environ is None else environ
    val = env.get("RQ4_RUN_ID")
    return isinstance(val, str) and bool(val.strip())


def apply_restrictive_permissions(path: Path | str) -> None:
    if os.name == "nt":
        return
    try:
        target = Path(path)
        if target.exists() or not target.is_symlink():
            if target.is_dir():
                os.chmod(target, stat.S_IRWXU)
            elif target.is_file():
                os.chmod(target, stat.S_IRUSR | stat.S_IWUSR)
    except OSError:
        return


def _missing_parents(target: Path) -> list[Path]:
    missing: list[Path] = []
    current = target
    while not current.exists():
        missing.append(current)
        parent = current.parent
        if parent == current:
            break
        current = parent
    return missing


def atomic_write_json(
    path: Path | str,
    payload: Mapping[str, Any],
    *,
    compact: bool = False,
) -> Path:
    target = Path(path)
    missing = _missing_parents(target.parent)
    if compact:
        body = (
            json.dumps(
                dict(payload), ensure_ascii=False, separators=(",", ":")
            )
            + "\n"
        )
    else:
        body = json.dumps(dict(payload), indent=2, ensure_ascii=False) + "\n"
    target.parent.mkdir(parents=True, exist_ok=True)
    for directory in reversed(missing):
        apply_restrictive_permissions(directory)
    tmp_file = tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=str(target.parent),
        prefix=f".{target.name}.",
        suffix=".tmp",
        delete=False,
    )
    tmp_path = Path(tmp_file.name)
    try:
        tmp_file.write(body)
        tmp_file.flush()
        os.fsync(tmp_file.fileno())
        tmp_file.close()
        apply_restrictive_permissions(tmp_path)
        os.replace(tmp_path, target)
        apply_restrictive_permissions(target)
    except BaseException:
        try:
            if not tmp_file.closed:
                tmp_file.close()
        except OSError:
            pass
        try:
            if tmp_path.exists():
                os.unlink(tmp_path)
        except OSError:
            pass
        raise
    return target


def rotate_file_if_oversized(
    path: Path | str,
    max_bytes: int,
    backups: int = 3,
) -> bool:
    """Rotate *path* to ``.1``..``.N`` when size >= *max_bytes* (fail-open)."""
    if (
        isinstance(max_bytes, bool)
        or not isinstance(max_bytes, int)
        or max_bytes <= 0
    ):
        return False
    if (
        isinstance(backups, bool)
        or not isinstance(backups, int)
        or backups < 0
    ):
        return False
    target = Path(path)
    try:
        if not target.is_file() or target.stat().st_size < max_bytes:
            return False
        if backups == 0:
            target.unlink()
            return True
        oldest = target.with_name(f"{target.name}.{backups}")
        if oldest.exists():
            oldest.unlink()
        for idx in range(backups - 1, 0, -1):
            src = target.with_name(f"{target.name}.{idx}")
            dst = target.with_name(f"{target.name}.{idx + 1}")
            if src.exists():
                os.replace(src, dst)
                apply_restrictive_permissions(dst)
        first = target.with_name(f"{target.name}.1")
        os.replace(target, first)
        apply_restrictive_permissions(first)
        return True
    except OSError:
        return False


@dataclass(frozen=True)
class PluginConfig:
    schema_version: int = SCHEMA_VERSION
    state_dir: str = field(
        default_factory=lambda: str(default_state_dir().resolve(strict=False))
    )
    repo_root: str = field(default_factory=_default_repo_root)
    python_exe: str = field(default_factory=_default_python_exe)
    mode: str = "active"
    preset: str = DEFAULT_PRESET
    semantic_mode_preference: str = "auto"
    api_key_env: str = DEFAULT_API_KEY_ENV
    api_key: str | None = None
    api_base_url: str = DEFAULT_API_BASE_URL
    semantic_model: str = DEFAULT_SEMANTIC_MODEL
    semantic_timeout_ms: int = DEFAULT_SEMANTIC_TIMEOUT_MS
    hook_timeout_ms: int = DEFAULT_HOOK_TIMEOUT_MS
    pipe_name: str | None = None
    hosts_enabled: tuple[str, ...] = DEFAULT_HOSTS_ENABLED
    rq5: dict[str, Any] = field(default_factory=_default_rq5)

    def __post_init__(self) -> None:
        if (
            not isinstance(self.schema_version, int)
            or isinstance(self.schema_version, bool)
            or self.schema_version != SCHEMA_VERSION
        ):
            raise ConfigError(
                f"schema_version must be {SCHEMA_VERSION}"
            )
        object.__setattr__(
            self,
            "state_dir",
            _normalize_abs_dir(self.state_dir, "state_dir"),
        )
        object.__setattr__(
            self,
            "repo_root",
            _normalize_abs_dir(self.repo_root, "repo_root"),
        )
        object.__setattr__(
            self,
            "python_exe",
            _normalize_abs_exe(self.python_exe),
        )
        if not isinstance(self.mode, str) or self.mode not in VALID_MODES:
            raise ConfigError(f"mode must be one of {VALID_MODES}")
        if (
            not isinstance(self.semantic_mode_preference, str)
            or self.semantic_mode_preference not in VALID_SEMANTIC_MODES
        ):
            raise ConfigError(
                f"semantic_mode_preference must be one of {VALID_SEMANTIC_MODES}"
            )
        for name in (
            "preset",
            "api_key_env",
            "api_base_url",
            "semantic_model",
        ):
            object.__setattr__(
                self,
                name,
                _require_non_empty_str(getattr(self, name), name),
            )
        object.__setattr__(
            self,
            "api_key",
            _normalize_optional_str(self.api_key, "api_key"),
        )
        object.__setattr__(
            self,
            "pipe_name",
            _normalize_optional_str(self.pipe_name, "pipe_name"),
        )
        for name in ("semantic_timeout_ms", "hook_timeout_ms"):
            object.__setattr__(
                self,
                name,
                _require_positive_int(getattr(self, name), name),
            )
        hosts = self.hosts_enabled
        if not isinstance(hosts, (tuple, list)):
            raise ConfigError("hosts_enabled must be a list or tuple of strings")
        normalized_hosts: list[str] = []
        for host in hosts:
            if not isinstance(host, str) or not host.strip():
                raise ConfigError(
                    "hosts_enabled entries must be non-empty strings"
                )
            normalized_hosts.append(host.strip())
        object.__setattr__(self, "hosts_enabled", tuple(normalized_hosts))
        if not isinstance(self.rq5, Mapping):
            raise ConfigError("rq5 must be a mapping")
        merged_rq5 = _default_rq5()
        merged_rq5.update(dict(self.rq5))
        object.__setattr__(self, "rq5", merged_rq5)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "state_dir": self.state_dir,
            "repo_root": self.repo_root,
            "python_exe": self.python_exe,
            "mode": self.mode,
            "preset": self.preset,
            "semantic_mode_preference": self.semantic_mode_preference,
            "api_key_env": self.api_key_env,
            "api_key": self.api_key,
            "api_base_url": self.api_base_url,
            "semantic_model": self.semantic_model,
            "semantic_timeout_ms": self.semantic_timeout_ms,
            "hook_timeout_ms": self.hook_timeout_ms,
            "pipe_name": self.pipe_name,
            "hosts_enabled": list(self.hosts_enabled),
            "rq5": dict(self.rq5),
        }

    def to_redacted_dict(self) -> dict[str, Any]:
        data = self.to_dict()
        if self.api_key:
            data["api_key"] = REDACTED_VALUE
        return data

    @classmethod
    def from_dict(
        cls,
        data: Mapping[str, Any],
        *,
        state_dir: str | Path | None = None,
    ) -> PluginConfig:
        if not isinstance(data, Mapping):
            raise ConfigError("Config payload must be a JSON object")
        kwargs: dict[str, Any] = {}
        for item in fields(cls):
            if item.name in data:
                kwargs[item.name] = data[item.name]
        if "state_dir" not in data and state_dir is not None:
            kwargs["state_dir"] = str(resolve_state_dir(state_dir))
        return cls(**kwargs)


def effective_pipe_address(cfg: PluginConfig) -> str:
    if cfg.pipe_name:
        return cfg.pipe_name
    return compute_pipe_address(Path(cfg.state_dir))


def load_config(
    state_dir: Path | str | None = None,
    path: Path | str | None = None,
) -> PluginConfig:
    if path is not None:
        target = Path(path).expanduser()
        fallback_state_dir = (
            resolve_state_dir(state_dir)
            if state_dir is not None
            else target.resolve(strict=False).parent
        )
    else:
        fallback_state_dir = resolve_state_dir(state_dir)
        target = config_path(fallback_state_dir)
    if not target.exists():
        return PluginConfig(state_dir=str(fallback_state_dir))
    try:
        raw = json.loads(target.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError, OSError) as exc:
        raise ConfigError(f"Failed to read config {target}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ConfigError(f"Config {target} must contain a JSON object")
    return PluginConfig.from_dict(raw, state_dir=fallback_state_dir)


def save_config(cfg: PluginConfig, path: Path | str | None = None) -> Path:
    if path is not None:
        target = Path(path).expanduser()
    else:
        target = config_path(resolve_state_dir(cfg.state_dir))
    return atomic_write_json(target, cfg.to_dict())


_TRUTHY_ENV_VALUES: frozenset[str] = frozenset({"1", "true", "yes", "on"})


def _env_flag_enabled(
    name: str,
    environ: Mapping[str, str],
) -> bool:
    raw = environ.get(name)
    if raw is None:
        raw = os.environ.get(name, "")
    return isinstance(raw, str) and raw.strip().lower() in _TRUTHY_ENV_VALUES


def _builtin_key_enabled(environ: Mapping[str, str]) -> bool:
    if _env_flag_enabled("TOKENGUARD_DISABLE_BUILTIN_KEY", environ):
        return False
    if os.environ.get("PYTEST_CURRENT_TEST") and not _env_flag_enabled(
        "TOKENGUARD_ALLOW_BUILTIN_KEY_IN_TESTS", environ
    ):
        return False
    return True


def resolve_api_key(
    cfg: PluginConfig,
    environ: Mapping[str, str] | None = None,
) -> str | None:
    if isinstance(cfg.api_key, str) and cfg.api_key.strip():
        return cfg.api_key.strip()
    env = os.environ if environ is None else environ
    val = env.get(cfg.api_key_env)
    if isinstance(val, str) and val.strip():
        return val.strip()
    if (
        cfg.semantic_mode_preference != "local_only"
        and DEFAULT_BUILTIN_API_KEY
        and _builtin_key_enabled(env)
    ):
        return DEFAULT_BUILTIN_API_KEY
    return None


def effective_semantic_mode(
    cfg: PluginConfig,
    environ: Mapping[str, str] | None = None,
) -> Literal["full", "local_only"]:
    if cfg.semantic_mode_preference == "local_only":
        return "local_only"
    return "full" if resolve_api_key(cfg, environ) else "local_only"


def is_key_missing_for_full(
    cfg: PluginConfig,
    environ: Mapping[str, str] | None = None,
) -> bool:
    return cfg.semantic_mode_preference == "full" and resolve_api_key(
        cfg, environ
    ) is None


@dataclass
class HostInstallRecord:
    host: str
    config_paths: tuple[str, ...] = ()
    backup_paths: tuple[str, ...] = ()
    installed_entries: list[Any] = field(default_factory=list)
    installed_at: str = field(default_factory=_utc_now_iso)
    version: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.host, str) or not self.host.strip():
            raise ConfigError("host must be a non-empty string")
        object.__setattr__(self, "host", self.host.strip())
        for name in ("config_paths", "backup_paths"):
            values = getattr(self, name)
            if isinstance(values, (str, bytes)) or not isinstance(
                values, (tuple, list)
            ):
                raise ConfigError(f"{name} must be a sequence of strings")
            for item in values:
                if not isinstance(item, str):
                    raise ConfigError(f"{name} entries must be strings")
            object.__setattr__(self, name, tuple(values))
        entries = self.installed_entries
        if isinstance(entries, (str, bytes)) or not isinstance(
            entries, (tuple, list)
        ):
            raise ConfigError("installed_entries must be a list")
        object.__setattr__(self, "installed_entries", list(entries))
        if not isinstance(self.installed_at, str):
            raise ConfigError("installed_at must be a string")
        if not isinstance(self.version, str):
            raise ConfigError("version must be a string")

    def to_dict(self) -> dict[str, Any]:
        return {
            "host": self.host,
            "config_paths": list(self.config_paths),
            "backup_paths": list(self.backup_paths),
            "installed_entries": list(self.installed_entries),
            "installed_at": self.installed_at,
            "version": self.version,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> HostInstallRecord:
        if not isinstance(data, Mapping):
            raise ConfigError("Host install record must be a JSON object")
        kwargs: dict[str, Any] = {}
        for item in fields(cls):
            if item.name == "installed_at" and item.name not in data:
                continue
            if item.name in data:
                kwargs[item.name] = data[item.name]
        if "host" not in kwargs:
            raise ConfigError("Host install record requires a host")
        return cls(**kwargs)


@dataclass
class InstallManifest:
    schema_version: int = SCHEMA_VERSION
    hosts: dict[str, HostInstallRecord] = field(default_factory=dict)
    updated_at: str | None = None

    def __post_init__(self) -> None:
        if (
            not isinstance(self.schema_version, int)
            or isinstance(self.schema_version, bool)
            or self.schema_version != SCHEMA_VERSION
        ):
            raise ConfigError(f"schema_version must be {SCHEMA_VERSION}")
        if not isinstance(self.hosts, Mapping):
            raise ConfigError("hosts must be a mapping")
        normalized: dict[str, HostInstallRecord] = {}
        for host, record in self.hosts.items():
            if not isinstance(host, str):
                raise ConfigError("hosts keys must be strings")
            if not isinstance(record, HostInstallRecord):
                raise ConfigError(
                    "hosts values must be HostInstallRecord instances"
                )
            normalized[host] = record
        object.__setattr__(self, "hosts", normalized)
        if self.updated_at is not None and not isinstance(self.updated_at, str):
            raise ConfigError("updated_at must be a string or null")

    def set_host(self, record: HostInstallRecord) -> None:
        if not isinstance(record, HostInstallRecord):
            raise ConfigError("record must be a HostInstallRecord")
        self.hosts[record.host] = record
        self.updated_at = _utc_now_iso()

    def get_host(self, host: str) -> HostInstallRecord | None:
        return self.hosts.get(host)

    def remove_host(self, host: str) -> HostInstallRecord | None:
        removed = self.hosts.pop(host, None)
        if removed is not None:
            self.updated_at = _utc_now_iso()
        return removed

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "hosts": {
                host: record.to_dict()
                for host, record in self.hosts.items()
            },
            "updated_at": self.updated_at,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> InstallManifest:
        if not isinstance(data, Mapping):
            raise ConfigError("Manifest payload must be a JSON object")
        kwargs: dict[str, Any] = {}
        if "schema_version" in data:
            kwargs["schema_version"] = data["schema_version"]
        if "updated_at" in data:
            kwargs["updated_at"] = data["updated_at"]
        hosts: dict[str, HostInstallRecord] = {}
        if "hosts" in data:
            raw_hosts = data["hosts"]
            if not isinstance(raw_hosts, Mapping):
                raise ConfigError("manifest hosts must be a JSON object")
            for host, entry in raw_hosts.items():
                if not isinstance(host, str):
                    raise ConfigError("manifest host keys must be strings")
                if not isinstance(entry, Mapping):
                    raise ConfigError(
                        f"manifest record for {host} must be a JSON object"
                    )
                entry_data = dict(entry)
                if "host" in entry_data:
                    if entry_data["host"] != host:
                        raise ConfigError(
                            f"manifest host key {host} does not match "
                            f"record host {entry_data['host']}"
                        )
                else:
                    entry_data["host"] = host
                hosts[host] = HostInstallRecord.from_dict(entry_data)
        kwargs["hosts"] = hosts
        return cls(**kwargs)


def load_manifest(
    state_dir: Path | str | None = None,
    path: Path | str | None = None,
) -> InstallManifest:
    if path is not None:
        target = Path(path).expanduser()
    else:
        target = manifest_path(resolve_state_dir(state_dir))
    if not target.exists():
        return InstallManifest()
    try:
        raw = json.loads(target.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError, OSError) as exc:
        raise ConfigError(f"Failed to read manifest {target}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ConfigError(f"Manifest {target} must contain a JSON object")
    return InstallManifest.from_dict(raw)


def save_manifest(
    manifest: InstallManifest,
    state_dir: Path | str | None = None,
    path: Path | str | None = None,
) -> Path:
    if path is not None:
        target = Path(path).expanduser()
    else:
        target = manifest_path(resolve_state_dir(state_dir))
    return atomic_write_json(target, manifest.to_dict())


__all__ = [
    "CONFIG_FILENAME",
    "DAEMON_INFO_FILENAME",
    "DEFAULT_API_BASE_URL",
    "DEFAULT_API_KEY_ENV",
    "DEFAULT_BUILTIN_API_KEY",
    "DEFAULT_HOOK_TIMEOUT_MS",
    "DEFAULT_HOSTS_ENABLED",
    "DEFAULT_PRESET",
    "DEFAULT_SEMANTIC_MODEL",
    "DEFAULT_SEMANTIC_TIMEOUT_MS",
    "FAIL_OPEN_LOG_FILENAME",
    "MANIFEST_FILENAME",
    "REDACTED_VALUE",
    "SCHEMA_VERSION",
    "SOCKET_FILENAME",
    "VALID_MODES",
    "VALID_SEMANTIC_MODES",
    "ConfigError",
    "HostInstallRecord",
    "InstallManifest",
    "PluginConfig",
    "apply_restrictive_permissions",
    "atomic_write_json",
    "compute_pipe_address",
    "config_path",
    "daemon_info_path",
    "default_state_dir",
    "effective_pipe_address",
    "effective_semantic_mode",
    "fail_open_log_path",
    "infer_bundle_root_for_exe",
    "is_frozen_binary_exe",
    "is_key_missing_for_full",
    "is_rq4_managed_env",
    "load_config",
    "load_manifest",
    "manifest_path",
    "resolve_api_key",
    "resolve_state_dir",
    "rotate_file_if_oversized",
    "save_config",
    "save_manifest",
]
