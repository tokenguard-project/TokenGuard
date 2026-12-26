"""Source fingerprint and idempotency-key helpers."""

import hashlib
from pathlib import Path

from src.engine.platform.schemas.ingestion import SourceFingerprint

NORMALIZER_NAME = "openclaw-normalizer"
NORMALIZER_VERSION = "v1"


def compute_text_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def compute_file_fingerprint(
    path: Path,
    *,
    normalizer_name: str = NORMALIZER_NAME,
    normalizer_version: str = NORMALIZER_VERSION,
    display_path: str | None = None,
) -> SourceFingerprint:
    text = path.read_text(encoding="utf-8")
    stat = path.stat()
    if display_path is not None:
        source_path = display_path
    else:
        source_path = str(path)
    return SourceFingerprint(
        source_path=source_path,
        source_size_bytes=stat.st_size,
        source_mtime_ns=stat.st_mtime_ns,
        content_sha256=compute_text_sha256(text),
        normalizer_name=normalizer_name,
        normalizer_version=normalizer_version,
    )


def build_ingestion_key(fp: SourceFingerprint) -> str:
    """Build a deterministic ingestion key from a SourceFingerprint."""
    return f"{fp.content_sha256}:{fp.normalizer_name}:{fp.normalizer_version}"
