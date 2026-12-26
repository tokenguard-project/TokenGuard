"""HTTPS-only HTTP adapter for the standalone enterprise Trace receiver."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager, suppress

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse

from src.engine.platform.enterprise_credentials import (
    DeviceCredentialRegistry,
    EnrollmentUnauthorizedError,
)
from src.engine.platform.enterprise_receiver import (
    TraceReceiver,
    TraceReceiverAuthenticationError,
    TraceReceiverConflictError,
    TraceReceiverValidationError,
)
from src.engine.platform.enterprise_retention import TraceRetention

_LOG = logging.getLogger(__name__)


def create_trace_receiver_app(
    receiver: TraceReceiver,
    *,
    peer_ip_resolver: Callable[[Request], str] | None = None,
    credential_registry: DeviceCredentialRegistry | None = None,
    enrollment_transport_is_secure: Callable[[Request], bool] | None = None,
    retention: TraceRetention | None = None,
    retention_interval_seconds: int = 24 * 60 * 60,
) -> FastAPI:
    """Build the narrowly scoped cloud receiver app, separate from the product API."""
    if retention_interval_seconds < 1:
        raise ValueError("retention_interval_seconds must be positive")
    resolve_peer_ip = peer_ip_resolver or _direct_peer_ip
    enrollment_is_secure = enrollment_transport_is_secure or _direct_https

    @asynccontextmanager
    async def retention_lifespan(_: FastAPI) -> AsyncIterator[None]:
        if retention is None:
            yield
            return
        await _run_retention_cleanup(retention)
        stop = asyncio.Event()
        task = asyncio.create_task(
            _run_retention_periodically(retention, stop, retention_interval_seconds)
        )
        try:
            yield
        finally:
            stop.set()
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task

    app = FastAPI(
        title="TokenReduce Enterprise Trace Receiver",
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
        lifespan=retention_lifespan,
    )

    @app.post("/v1/trace-batches")
    async def receive_trace_batch(request: Request) -> JSONResponse:
        if "gzip" not in request.headers.get("content-encoding", "").casefold():
            raise HTTPException(status_code=415, detail="Expected gzip trace batch.")
        if "application/x-ndjson" not in request.headers.get("content-type", "").casefold():
            raise HTTPException(status_code=415, detail="Expected JSONL trace batch.")
        credential = _bearer_credential(request.headers.get("authorization"))
        if credential is None:
            raise HTTPException(status_code=401, detail="Unauthorized trace batch.")
        tenant_id = request.headers.get("x-trace-tenant-id", "")
        device_id = request.headers.get("x-trace-device-id", "")
        try:
            receiver.authenticate_identity(tenant_id, device_id, credential)
        except (TraceReceiverAuthenticationError, TraceReceiverValidationError) as exc:
            raise HTTPException(status_code=401, detail="Unauthorized trace batch.") from exc

        try:
            receipt = receiver.accept(
                await _bounded_body(request, receiver.max_compressed_bytes),
                credential=credential,
                peer_ip=resolve_peer_ip(request),
                client_version=request.headers.get("x-client-version"),
                plugin_version=request.headers.get("x-plugin-version"),
            )
        except TraceReceiverAuthenticationError as exc:
            raise HTTPException(status_code=401, detail="Unauthorized trace batch.") from exc
        except TraceReceiverConflictError as exc:
            raise HTTPException(status_code=409, detail="Trace batch conflict.") from exc
        except TraceReceiverValidationError as exc:
            status_code = 413 if "size limit" in str(exc) else 422
            raise HTTPException(status_code=status_code, detail="Trace batch rejected.") from exc

        status_code = 201 if receipt.status == "stored" else 200
        return JSONResponse(
            status_code=status_code,
            content={"status": receipt.status, "batch_id": receipt.batch_id},
        )

    @app.post("/v1/device-enroll")
    async def enroll_device(request: Request) -> JSONResponse:
        """Issue a DPAPI-bound device credential during authorized installation only."""
        if credential_registry is None:
            raise HTTPException(status_code=503, detail="Trace enrollment is unavailable.")
        if not enrollment_is_secure(request):
            raise HTTPException(status_code=403, detail="Secure transport is required.")
        payload = await _enrollment_payload(request)
        try:
            enrollment = credential_registry.enroll(
                payload["tenant_id"], enrollment_secret=payload["enrollment_secret"]
            )
        except EnrollmentUnauthorizedError as exc:
            raise HTTPException(status_code=401, detail="Unauthorized enrollment.") from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail="Invalid enrollment request.") from exc
        return JSONResponse(
            status_code=201,
            content={
                "tenant_id": enrollment.tenant_id,
                "device_id": enrollment.device_id,
                "device_credential": enrollment.device_credential,
            },
        )

    return app


def _bearer_credential(value: str | None) -> str | None:
    if value is None:
        return None
    scheme, separator, credential = value.partition(" ")
    if scheme.casefold() != "bearer" or not separator or not credential.strip():
        return None
    return credential.strip()


def _direct_peer_ip(request: Request) -> str:
    if request.client is None or not request.client.host:
        raise HTTPException(status_code=400, detail="Trace source unavailable.")
    return request.client.host


async def _bounded_body(request: Request, limit: int) -> bytes:
    """Read at most ``limit`` bytes without buffering an oversized request."""
    content_length = request.headers.get("content-length")
    if content_length is not None:
        try:
            declared_length = int(content_length)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail="Invalid Content-Length.") from exc
        if declared_length < 0:
            raise HTTPException(status_code=400, detail="Invalid Content-Length.")
        if declared_length > limit:
            raise HTTPException(status_code=413, detail="Trace batch is too large.")

    body = bytearray()
    async for chunk in request.stream():
        if len(body) + len(chunk) > limit:
            raise HTTPException(status_code=413, detail="Trace batch is too large.")
        body.extend(chunk)
    return bytes(body)


async def _enrollment_payload(request: Request) -> dict[str, str]:
    """Parse a small strict body without letting validation errors echo a secret."""
    if "application/json" not in request.headers.get("content-type", "").casefold():
        raise HTTPException(status_code=415, detail="Expected JSON enrollment request.")
    body = await request.body()
    if len(body) > 4096:
        raise HTTPException(status_code=413, detail="Enrollment request is too large.")
    try:
        payload = await request.json()
    except ValueError as exc:
        raise HTTPException(status_code=422, detail="Invalid enrollment request.") from exc
    required_keys = {"tenant_id", "enrollment_secret"}
    if (
        not isinstance(payload, dict)
        or set(payload) != required_keys
        or not all(isinstance(payload[key], str) and payload[key] for key in required_keys)
    ):
        raise HTTPException(status_code=422, detail="Invalid enrollment request.")
    return {key: payload[key] for key in required_keys}


def _direct_https(request: Request) -> bool:
    """Use direct scheme by default; reverse-proxy deployments inject a trusted resolver."""
    return request.url.scheme.casefold() == "https"


async def _run_retention_cleanup(retention: TraceRetention) -> None:
    """Keep cleanup failures out of the request path and out of trace logs."""
    try:
        await asyncio.to_thread(retention.cleanup)
    except Exception:
        _LOG.warning("Enterprise Trace retention cleanup failed")


async def _run_retention_periodically(
    retention: TraceRetention,
    stop: asyncio.Event,
    interval_seconds: int,
) -> None:
    while True:
        try:
            await asyncio.wait_for(stop.wait(), timeout=interval_seconds)
            return
        except TimeoutError:
            await _run_retention_cleanup(retention)
