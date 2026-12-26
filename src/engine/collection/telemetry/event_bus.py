"""In-process event bus for OTel telemetry events.

Publishes events from the OTLP receiver to all SSE subscribers
so the frontend can receive real-time updates without polling.

Events:
  receiver_status  — collector connected/disconnected, ingest counts
  session_created  — new session_id discovered in otel_spans
  session_updated  — existing session received new spans (includes session_id)
  ingestion_error  — decode or persistence error
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from dataclasses import dataclass, field
from typing import Any, AsyncIterator

logger = logging.getLogger(__name__)


@dataclass
class TelemetryEvent:
    event: str
    data: dict[str, Any] = field(default_factory=dict)

    def to_sse(self) -> str:
        return f"event: {self.event}\ndata: {json.dumps(self.data, default=str)}\n\n"


class TelemetryEventBus:
    """Simple pub/sub event bus using asyncio.Queue per subscriber."""

    def __init__(self):
        self._queues: list[asyncio.Queue[TelemetryEvent | None]] = []

    def publish(self, event: TelemetryEvent) -> None:
        """Push an event to all active subscribers."""
        dead: list[int] = []
        for i, q in enumerate(self._queues):
            try:
                q.put_nowait(event)
            except asyncio.QueueFull:
                dead.append(i)
        # Clean up dead queues (reverse order to preserve indices)
        for i in reversed(dead):
            self._queues.pop(i)

    async def subscribe(self) -> AsyncIterator[TelemetryEvent]:
        """Subscribe to events. Returns an async generator that yields events.

        Usage:
            async for event in bus.subscribe():
                yield event.to_sse()
        """
        # Use a generous queue size; if client is slow, drop oldest events
        queue: asyncio.Queue[TelemetryEvent | None] = asyncio.Queue(maxsize=256)
        self._queues.append(queue)
        try:
            while True:
                event = await queue.get()
                if event is None:
                    break
                yield event
        finally:
            if queue in self._queues:
                self._queues.remove(queue)

    @property
    def subscriber_count(self) -> int:
        return len(self._queues)


# Global singleton
_bus: TelemetryEventBus | None = None


def get_event_bus() -> TelemetryEventBus:
    global _bus
    if _bus is None:
        _bus = TelemetryEventBus()
    return _bus


# ── Convenience publish helpers ──


def publish_session_updated(session_id: str) -> None:
    get_event_bus().publish(TelemetryEvent(
        event="session_updated",
        data={"session_id": session_id, "timestamp": int(time.time())},
    ))


def publish_session_created(session_id: str) -> None:
    get_event_bus().publish(TelemetryEvent(
        event="session_created",
        data={"session_id": session_id, "timestamp": int(time.time())},
    ))


def publish_receiver_status(
    connected: bool,
    span_count: int = 0,
    log_count: int = 0,
    metric_count: int = 0,
    error_count: int = 0,
) -> None:
    get_event_bus().publish(TelemetryEvent(
        event="receiver_status",
        data={
            "connected": connected,
            "ingested_span_count": span_count,
            "ingested_log_count": log_count,
            "ingested_metric_count": metric_count,
            "decode_error_count": error_count,
            "timestamp": int(time.time()),
        },
    ))


def publish_ingestion_error(signal: str, message: str) -> None:
    get_event_bus().publish(TelemetryEvent(
        event="ingestion_error",
        data={"signal": signal, "message": message, "timestamp": int(time.time())},
    ))
