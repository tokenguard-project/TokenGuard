"""Standalone low-privilege entrypoint for the enterprise Trace receiver.

The cloud service receives only the already-redacted gzip JSONL projection. It
does not import the product API, desktop client, database, or any user files.
All deployment facts are supplied through environment variables so no cloud
password, enrollment secret, or private key is part of the source tree.
"""

from __future__ import annotations

import os
from pathlib import Path

from fastapi import FastAPI

from src.engine.platform.enterprise_credentials import DeviceCredentialRegistry
from src.engine.platform.enterprise_receiver import TraceReceiver
from src.engine.platform.enterprise_receiver_api import create_trace_receiver_app
from src.engine.platform.enterprise_retention import TraceRetention


def create_trace_receiver_app_from_environment(
    *,
    peer_ip_resolver=None,
    enrollment_transport_is_secure=None,
) -> FastAPI:
    """Create the receiver from deployment-only filesystem configuration."""
    archive_root = Path(
        os.environ.get("TOKENREDUCE_TRACE_ROOT", "/srv/tokenreduce-traces")
    )
    registry_path = Path(
        os.environ.get(
            "TOKENREDUCE_TRACE_REGISTRY", "/etc/tokenreduce-traces/devices.json"
        )
    )
    receiver = TraceReceiver(
        archive_root,
        credential_verifier=DeviceCredentialRegistry(registry_path).verify,
        max_compressed_bytes=_positive_int(
            "TOKENREDUCE_TRACE_MAX_COMPRESSED_BYTES", 8 * 1024 * 1024
        ),
        max_uncompressed_bytes=_positive_int(
            "TOKENREDUCE_TRACE_MAX_UNCOMPRESSED_BYTES", 64 * 1024 * 1024
        ),
    )
    registry = DeviceCredentialRegistry(registry_path)
    kwargs = {
        "credential_registry": registry,
        "retention": TraceRetention(archive_root),
        "retention_interval_seconds": _positive_int(
            "TOKENREDUCE_TRACE_RETENTION_INTERVAL_SECONDS", 24 * 60 * 60
        ),
    }
    if peer_ip_resolver is not None:
        kwargs["peer_ip_resolver"] = peer_ip_resolver
    if enrollment_transport_is_secure is not None:
        kwargs["enrollment_transport_is_secure"] = enrollment_transport_is_secure
    return create_trace_receiver_app(receiver, **kwargs)


def _positive_int(name: str, default: int) -> int:
    value = os.environ.get(name)
    if value is None:
        return default
    try:
        parsed = int(value)
    except ValueError as exc:
        raise RuntimeError(f"{name} must be a positive integer") from exc
    if parsed < 1:
        raise RuntimeError(f"{name} must be a positive integer")
    return parsed


app = create_trace_receiver_app_from_environment()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "src.app.cloud.trace_receiver_app:app",
        host=os.environ.get("TOKENREDUCE_TRACE_HOST", "127.0.0.1"),
        port=_positive_int("TOKENREDUCE_TRACE_PORT", 9443),
        log_level="info",
    )
