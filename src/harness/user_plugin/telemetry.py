"""Whitelisted redacted telemetry logger and RQ5 session ledger store."""

from __future__ import annotations

import copy
import json
import math
import re
import threading
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.harness.user_plugin.config import (
    REDACTED_VALUE,
    apply_restrictive_permissions,
    atomic_write_json,
    fail_open_log_path,
    rotate_file_if_oversized,
)

TELEMETRY_FILENAME: str = "telemetry.jsonl"
TELEMETRY_MAX_BYTES: int = 20 * 1024 * 1024
TELEMETRY_BACKUPS: int = 3
SESSIONS_FILENAME: str = "rq5_sessions.json"
MAX_METADATA_STR_LEN: int = 256
MAX_PATH_STR_LEN: int = 1024

ALLOWED_TELEMETRY_KEYS: frozenset[str] = frozenset(
    {
        "ts",
        "event_type",
        "host",
        "root_session_id",
        "session_id",
        "scope",
        "actor_id",
        "generation",
        "participant_id",
        "period",
        "sequence",
        "task_id",
        "condition",
        "semantic_mode",
        "effective_preset",
        "policy_digest",
        "harness_version",
        "hook_event_name",
        "decision",
        "lever_ids",
        "proposed_count",
        "written_count",
        "acked_count",
        "suppressed_stop_block",
        "latency_ms",
        "fail_open_reason",
        "truncated",
        "turn_index",
        "model",
        "aux_input_tokens",
        "aux_output_tokens",
        "aux_cost_usd",
        "est_saved_tokens",
        "net_saved_tokens",
        "subtype",
    }
)

_ALLOWED_SESSION_KEYS: frozenset[str] = frozenset(
    {
        "root_session_id",
        "host",
        "condition",
        "participant_id",
        "period",
        "sequence",
        "task_id",
        "semantic_mode",
        "effective_preset",
        "policy_digest",
        "harness_version",
        "enrolled_at",
        "truncated",
        "truncated_reason",
        "baseline_usage",
        "native_log_path",
        "aux_usage",
    }
)

_SK_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9])sk-[A-Za-z0-9_-]{8,}")
_BEARER_RE = re.compile(r"Bearer\s+\S+", re.IGNORECASE)
_API_KEY_RE = re.compile(r"api[_-]?key\s*[:=]\s*\S+", re.IGNORECASE)
_SECRET_RES = (_SK_TOKEN_RE, _BEARER_RE, _API_KEY_RE)

_PLAIN_FAIL_OPEN_TS_RE = re.compile(
    r"^(\d{4}-\d{2}-\d{2}T[\d:.+Z-]+)\s+(.*)$"
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def scrub_text(
    value: str,
    *,
    redact: bool = True,
    max_len: int = MAX_METADATA_STR_LEN,
) -> str:
    """Redact secret-like substrings and truncate to *max_len* characters."""
    text = value if isinstance(value, str) else str(value)
    if redact:
        for pattern in _SECRET_RES:
            text = pattern.sub(REDACTED_VALUE, text)
    if len(text) > max_len:
        text = text[:max_len]
    return text


def _sanitize_scalar(
    value: Any, *, redact: bool, max_len: int
) -> tuple[bool, Any]:
    if value is None or isinstance(value, bool) or isinstance(value, int):
        return True, value
    if isinstance(value, float):
        return True, (value if math.isfinite(value) else None)
    if isinstance(value, str):
        return True, scrub_text(value, redact=redact, max_len=max_len)
    return False, None


def sanitize_telemetry_record(
    record: Mapping[str, Any], *, redact: bool = True
) -> dict[str, Any]:
    """Keep only whitelisted keys with safe scalar/list values."""
    sanitized: dict[str, Any] = {}
    for key, value in record.items():
        if key not in ALLOWED_TELEMETRY_KEYS:
            continue
        if isinstance(value, Mapping) or isinstance(value, dict):
            continue
        if isinstance(value, (list, tuple)):
            items: list[Any] = []
            for item in value:
                if isinstance(item, (Mapping, dict)):
                    continue
                ok, clean = _sanitize_scalar(
                    item, redact=redact, max_len=MAX_METADATA_STR_LEN
                )
                if ok:
                    items.append(clean)
            sanitized[key] = items
            continue
        ok, clean = _sanitize_scalar(
            value, redact=redact, max_len=MAX_METADATA_STR_LEN
        )
        if ok:
            sanitized[key] = clean
    return sanitized


def _ensure_dir_with_permissions(target: Path) -> None:
    missing: list[Path] = []
    current = target
    while not current.exists():
        missing.append(current)
        parent = current.parent
        if parent == current:
            break
        current = parent
    target.mkdir(parents=True, exist_ok=True)
    for directory in reversed(missing):
        apply_restrictive_permissions(directory)


class TelemetryLogger:
    """Append-only JSONL telemetry writer with whitelist filtering."""

    def __init__(
        self,
        state_dir: Path | str,
        *,
        redact: bool = True,
        filename: str = TELEMETRY_FILENAME,
    ) -> None:
        self.state_dir = Path(state_dir)
        self.path = self.state_dir / filename
        self.redact = bool(redact)
        self._lock = threading.Lock()

    def log_event(self, record: Mapping[str, Any]) -> dict[str, Any]:
        cleaned = sanitize_telemetry_record(record, redact=self.redact)
        if "ts" not in cleaned or cleaned["ts"] is None:
            cleaned["ts"] = _utc_now_iso()
        with self._lock:
            _ensure_dir_with_permissions(self.path.parent)
            rotate_file_if_oversized(
                self.path, TELEMETRY_MAX_BYTES, backups=TELEMETRY_BACKUPS
            )
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(cleaned, ensure_ascii=False) + "\n")
                handle.flush()
            apply_restrictive_permissions(self.path)
        return cleaned

    def read_events(
        self,
        *,
        root_session_id: str | None = None,
        host: str | None = None,
    ) -> list[dict[str, Any]]:
        if not self.path.is_file():
            return []
        events: list[dict[str, Any]] = []
        with self._lock:
            try:
                text = self.path.read_text(encoding="utf-8")
            except OSError:
                return []
        for raw_line in text.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(obj, dict):
                continue
            if root_session_id is not None and obj.get("root_session_id") != root_session_id:
                continue
            if host is not None and obj.get("host") != host:
                continue
            events.append(obj)
        return events


class SessionLedgerStore:
    """Atomic JSON-backed ledger of enrolled RQ5 sessions."""

    def __init__(
        self,
        state_dir: Path | str,
        *,
        filename: str = SESSIONS_FILENAME,
    ) -> None:
        self.state_dir = Path(state_dir)
        self.path = self.state_dir / filename
        self._lock = threading.Lock()

    def _load_locked(self) -> dict[str, Any]:
        if not self.path.is_file():
            return {"schema_version": 1, "sessions": {}}
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise ValueError(f"Invalid session ledger {self.path}: {exc}") from exc
        if not isinstance(raw, dict):
            raise ValueError(f"Session ledger {self.path} must be a JSON object")
        sessions = raw.get("sessions", {})
        if not isinstance(sessions, dict):
            raise ValueError(
                f"Session ledger {self.path} sessions must be a JSON object"
            )
        return {"schema_version": 1, "sessions": sessions}

    def _save_locked(self, payload: Mapping[str, Any]) -> None:
        atomic_write_json(self.path, payload)

    @staticmethod
    def _sanitize_session_value(
        val: Any,
        *,
        redact: bool = True,
        max_len: int = MAX_METADATA_STR_LEN,
    ) -> Any:
        if val is None or isinstance(val, bool) or isinstance(val, int):
            return val
        if isinstance(val, float):
            return val if math.isfinite(val) else None
        if isinstance(val, str):
            return scrub_text(val, redact=redact, max_len=max_len)
        if isinstance(val, (list, tuple)):
            return [
                SessionLedgerStore._sanitize_session_value(
                    item, redact=redact, max_len=max_len
                )
                for item in val
            ]
        if isinstance(val, Mapping):
            return {
                str(key): SessionLedgerStore._sanitize_session_value(
                    item, redact=redact, max_len=max_len
                )
                for key, item in val.items()
            }
        return None

    def _sanitize_fields(
        self, fields: Mapping[str, Any], *, redact: bool = True
    ) -> dict[str, Any]:
        cleaned: dict[str, Any] = {}
        for key, value in fields.items():
            if key == "native_log_path" and isinstance(value, str):
                cleaned[key] = scrub_text(
                    value, redact=redact, max_len=MAX_PATH_STR_LEN
                )
            else:
                cleaned[key] = self._sanitize_session_value(
                    value,
                    redact=redact,
                    max_len=MAX_METADATA_STR_LEN,
                )
        return cleaned

    def upsert_session(
        self, root_session_id: str, **fields: Any
    ) -> dict[str, Any]:
        if not isinstance(root_session_id, str) or not root_session_id.strip():
            raise ValueError("root_session_id must be a non-empty string")
        key = root_session_id.strip()
        with self._lock:
            payload = self._load_locked()
            sessions = payload["sessions"]
            existing = sessions.get(key)
            merged: dict[str, Any] = (
                dict(existing) if isinstance(existing, Mapping) else {}
            )
            for name, value in fields.items():
                if name in _ALLOWED_SESSION_KEYS:
                    merged[name] = value
            merged.setdefault("enrolled_at", _utc_now_iso())
            merged.setdefault("truncated", False)
            merged.setdefault("truncated_reason", None)
            cleaned = self._sanitize_fields(merged, redact=True)
            cleaned["root_session_id"] = key
            sessions[key] = cleaned
            self._save_locked({"schema_version": 1, "sessions": sessions})
            return copy.deepcopy(cleaned)

    def get_session(self, root_session_id: str) -> dict[str, Any] | None:
        if not isinstance(root_session_id, str):
            return None
        key = root_session_id.strip()
        with self._lock:
            payload = self._load_locked()
            entry = payload["sessions"].get(key)
            if not isinstance(entry, Mapping):
                return None
            return copy.deepcopy(dict(entry))

    def list_sessions(self) -> list[dict[str, Any]]:
        with self._lock:
            payload = self._load_locked()
            entries = [
                copy.deepcopy(dict(entry))
                for entry in payload["sessions"].values()
                if isinstance(entry, Mapping)
            ]
        entries.sort(
            key=lambda entry: (
                entry.get("enrolled_at") or "",
                entry.get("root_session_id") or "",
            )
        )
        return entries

    def mark_truncated(self, root_session_id: str, reason: str) -> dict[str, Any]:
        return self.upsert_session(
            root_session_id,
            truncated=True,
            truncated_reason=scrub_text(str(reason), redact=True),
        )


def _parse_iso_ts(value: Any) -> datetime | None:
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        dt = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def read_fail_open_summary(
    state_dir: Path | str, *, since_ts: str | None = None
) -> dict[str, Any]:
    """Summarize ``fail_open.log`` records without ever raising on bad lines."""
    path = fail_open_log_path(state_dir)
    base: dict[str, Any] = {
        "path": str(path),
        "exists": False,
        "total_count": 0,
        "by_reason": {},
        "by_host": {},
        "by_hook_event": {},
        "last_ts": None,
        "unparsed_lines": 0,
    }
    if not path.is_file():
        return base

    base["exists"] = True
    since_dt = _parse_iso_ts(since_ts) if since_ts is not None else None
    last_dt: datetime | None = None
    last_ts: str | None = None

    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return base

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        ts: Any = None
        reason_val: Any = None
        host_val: Any = None
        hook_val: Any = None

        if line.startswith("{"):
            try:
                obj = json.loads(line)
            except Exception:
                base["unparsed_lines"] += 1
                reason_val = "unparsed"
            else:
                if isinstance(obj, Mapping):
                    ts = obj.get("ts")
                    reason_val = (
                        obj.get("reason")
                        or obj.get("fail_open_reason")
                        or obj.get("error")
                    )
                    host_val = obj.get("host")
                    hook_val = obj.get("hook_event_name")
                    if reason_val is None:
                        reason_val = "unknown"
                else:
                    base["unparsed_lines"] += 1
                    reason_val = "unparsed"
        else:
            match = _PLAIN_FAIL_OPEN_TS_RE.match(line)
            if match:
                ts = match.group(1)
                reason_val = match.group(2)
            else:
                reason_val = line

        if since_ts is not None:
            if ts is None:
                continue
            ts_dt = _parse_iso_ts(ts)
            if ts_dt is None:
                continue
            if since_dt is not None and ts_dt < since_dt:
                continue

        reason_raw = (
            str(reason_val) if reason_val is not None else "unknown"
        ).strip()
        if not reason_raw:
            reason_raw = "unknown"
        reason = scrub_text(reason_raw, redact=True)

        base["total_count"] += 1
        by_reason = base["by_reason"]
        by_reason[reason] = by_reason.get(reason, 0) + 1

        if host_val is not None and str(host_val).strip():
            host = scrub_text(str(host_val), redact=True)
            by_host = base["by_host"]
            by_host[host] = by_host.get(host, 0) + 1

        if hook_val is not None and str(hook_val).strip():
            hook = scrub_text(str(hook_val), redact=True)
            by_hook = base["by_hook_event"]
            by_hook[hook] = by_hook.get(hook, 0) + 1

        if ts is not None:
            ts_text = str(ts)
            ts_dt = _parse_iso_ts(ts_text)
            if ts_dt is not None:
                if last_dt is None or ts_dt > last_dt:
                    last_dt = ts_dt
                    last_ts = ts_text
            elif last_ts is None:
                last_ts = ts_text
    base["last_ts"] = last_ts
    return base


__all__ = [
    "ALLOWED_TELEMETRY_KEYS",
    "MAX_METADATA_STR_LEN",
    "SESSIONS_FILENAME",
    "TELEMETRY_FILENAME",
    "SessionLedgerStore",
    "TelemetryLogger",
    "read_fail_open_summary",
    "sanitize_telemetry_record",
    "scrub_text",
]
