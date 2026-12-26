"""Safe expiry for received enterprise Trace batches and metadata-only receipts."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

_RETENTION_DAYS = {"structured": 90, "full": 7}
_MANIFEST_SUFFIX = ".jsonl.gz.manifest"


@dataclass(frozen=True)
class TraceRetentionResult:
    """Counts from one retention run; no trace content is included."""

    expired_structured: int
    expired_full: int
    skipped: int


class TraceRetention:
    """Remove only recognized expired Trace artifacts below the receiver data root."""

    def __init__(self, root: Path) -> None:
        self._root = Path(root)

    def cleanup(self, *, now: datetime | None = None) -> TraceRetentionResult:
        """Apply the 90-day structured and 7-day full-diagnostic retention policy."""
        server_now = _as_utc(now or datetime.now(UTC))
        data_root = self._root / "data"
        if not data_root.is_dir():
            return TraceRetentionResult(0, 0, 0)

        expired_structured = 0
        expired_full = 0
        skipped = 0
        receipt_index = self._receipt_index()
        for manifest_path in sorted(data_root.rglob("*.manifest")):
            level = self._expired_level(manifest_path, server_now)
            if level is None:
                skipped += 1
                continue
            if level == "current":
                continue
            if not self._delete_artifact(manifest_path, receipt_index):
                skipped += 1
                continue
            if level == "structured":
                expired_structured += 1
            else:
                expired_full += 1
        return TraceRetentionResult(expired_structured, expired_full, skipped)

    def _expired_level(self, manifest_path: Path, now: datetime) -> str | None:
        if (
            manifest_path.is_symlink()
            or not manifest_path.is_file()
            or not manifest_path.name.endswith(_MANIFEST_SUFFIX)
        ):
            return None
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            level = str(manifest["collection_level"])
            received_at = _parse_utc(str(manifest["received_at"]))
            retention_days = _RETENTION_DAYS[level]
        except (KeyError, TypeError, ValueError, json.JSONDecodeError):
            return None
        if now - received_at < timedelta(days=retention_days):
            return "current"
        return level

    def _delete_artifact(self, manifest_path: Path, receipt_index: dict[str, list[Path]]) -> bool:
        data_path = manifest_path.with_name(manifest_path.name.removesuffix(".manifest"))
        if data_path.is_symlink() or (data_path.exists() and not data_path.is_file()):
            return False
        try:
            if data_path.exists():
                data_path.unlink()
            manifest_path.unlink()
            relative_manifest = str(manifest_path.relative_to(self._root))
            for receipt_path in receipt_index.get(relative_manifest, []):
                receipt_path.unlink(missing_ok=True)
        except OSError:
            return False
        return True

    def _receipt_index(self) -> dict[str, list[Path]]:
        receipt_root = self._root / "receipts"
        if not receipt_root.is_dir():
            return {}
        index: dict[str, list[Path]] = {}
        for receipt_path in receipt_root.glob("*.json"):
            if receipt_path.is_symlink() or not receipt_path.is_file():
                continue
            try:
                receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
                manifest_path = str(receipt["manifest_relative_path"])
            except (KeyError, TypeError, ValueError, json.JSONDecodeError):
                continue
            index.setdefault(manifest_path, []).append(receipt_path)
        return index


def _as_utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        raise ValueError("retention timestamp must be timezone-aware")
    return value.astimezone(UTC)


def _parse_utc(value: str) -> datetime:
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    return _as_utc(parsed)
