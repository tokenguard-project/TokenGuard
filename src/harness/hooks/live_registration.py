"""Fail-open Claude hook forwarding for live-action observation only."""

from __future__ import annotations

import ipaddress
import json
import sys
from typing import TextIO
from urllib import request as urllib_request
from urllib.parse import urlsplit

_MAX_INPUT_CHARS = 65_536
# The backend derives this hook's session-root authority from the request's
# socket peer (this process's Claude ancestor), which it resolves by scanning
# the OS connection table while THIS request is still open. The POST is
# therefore synchronous and its timeout must comfortably cover that scan +
# response, or the socket closes mid-scan and the root can never be attributed.
_NETWORK_TIMEOUT_SECONDS = 2.0
_FORWARDED_FIELDS = (
    "hook_event_name",
    "session_id",
    "tool_use_id",
    "tool_name",
    "tool_input",
)


def _open_backend_request(request: urllib_request.Request, *, timeout: float):
    hostname = urlsplit(request.full_url).hostname
    try:
        is_loopback = hostname is not None and ipaddress.ip_address(hostname).is_loopback
    except ValueError:
        is_loopback = hostname == "localhost"
    if is_loopback:
        opener = urllib_request.build_opener(urllib_request.ProxyHandler({}))
        return opener.open(request, timeout=timeout)
    return urllib_request.urlopen(request, timeout=timeout)


def _post_backend(body: bytes, backend_url: str, *, stderr: TextIO) -> None:
    """Best-effort POST of one forwarded hook event. Never raises."""
    try:
        endpoint = f"{backend_url.rstrip('/')}/api/telemetry/live-hook"
        request = urllib_request.Request(
            endpoint,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with _open_backend_request(request, timeout=_NETWORK_TIMEOUT_SECONDS) as response:
            response.read(1024)
    except Exception:
        stderr.write("live hook observation unavailable\n")


def main(
    stdin: TextIO = sys.stdin,
    stdout: TextIO = sys.stdout,
    *,
    stderr: TextIO = sys.stderr,
    backend_url: str = "http://127.0.0.1:8000",
) -> int:
    """Forward one native hook event while never changing Claude's decision.

    This hook only OBSERVES; it always fails open (writes ``{}``). Claude's
    decision is written and flushed FIRST so nothing about the backend delivery
    can alter it.

    The POST is then made **synchronously**: the backend attributes the session
    root by resolving THIS request's socket peer (the hook's Claude ancestor)
    while the request is open, so the connection must stay ESTABLISHED for the
    whole round-trip. A fire-and-forget dispatch would let this process exit and
    drop the socket mid-scan, leaving the backend with no trusted root — so the
    session's live resource sampling could never start. Latency here is
    dominated by Python start-up regardless; the Claude-side hook ``timeout``
    (see the desktop hook config) must cover start-up + this round-trip.
    """
    body: bytes | None = None
    try:
        raw = stdin.read(_MAX_INPUT_CHARS + 1)
        if len(raw) > _MAX_INPUT_CHARS:
            raise ValueError("input too large")
        payload = json.loads(raw)
        if not isinstance(payload, dict):
            raise ValueError("expected object")

        forwarded = {
            field: payload[field]
            for field in _FORWARDED_FIELDS
            if field in payload
        }
        body = json.dumps(
            forwarded,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    except Exception:
        stderr.write("live hook observation unavailable\n")

    # Deliver Claude's decision first (never altered by the delivery below).
    stdout.write("{}\n")
    stdout.flush()

    if body is not None:
        _post_backend(body, backend_url, stderr=stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
