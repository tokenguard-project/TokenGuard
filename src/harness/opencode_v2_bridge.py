"""Local NDJSON control-plane bridge for the OpenCode V2.1.2 plugin.

This module is deliberately *not* a network proxy.  It owns one local IPC
boundary and nothing else: the plugin writes one JSON request per line on
stdin and reads one JSON response per line from stdout.

Two entry points exist:

* :func:`main` is the production entry.  It serves the private v=2 frames
  defined by :mod:`src.harness.bridge_protocol` and dispatches every fact
  through the C32 native-session submit bound to the ``opencode`` run.  The
  bridge process therefore owns no unique session state; a restart with the
  same hot owner replays the stored receipt and a lost owner is reported as
  an error instead of silently starting over.
* :func:`bound_dispatch` is the registration point for the approved runner.
  It binds ``OpenCodeOnlineBridge.handle_bound`` to the runner's
  ``dispatch(binding, fact) -> Receipt`` signature, so every fact runs inside
  the C31 cell and the shared trajectory ledger.
* :func:`serve_ndjson_stream` is the original single-process explicit-test
  bridge (fixed to test-only semantics).  It is kept for the adapter tests
  that inject a real ``OpenCodeOnlineBridge``; it never serves v=2 frames, so
  the two modes cannot be mixed in one stream.

Legacy response shapes (test-only path)::

    {"ok": true, "result": {...}}
    {"ok": false, "error_code": "...", "error": "..."}

Usage::

    py -3.13 -m src.harness.opencode_v2_bridge

``RQ4_NATIVE_ROOT`` (or the older ``RQ4_STATE_DIR``) names the C32 run
directory.  ``RQ4_ABLATION_ARM`` still selects the policy arm for the
legacy test bridge.
"""

from __future__ import annotations

import json
import os
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import TextIO

from src.engine.agent_adapters.contracts import AgentAdapterContractError
from src.engine.agent_adapters.opencode import OpenCodeOnlineBridge
from src.harness.bridge_protocol import (
    EXIT_CONFIG,
    MIXED,
    serve_frames,
)
from src.harness.native_session import submit
from src.harness.receipt_store import Receipt

__all__ = [
    "bound_dispatch",
    "main",
    "serve_frames",
    "serve_ndjson_stream",
]

_INVALID_REQUEST_CODE = "OPENCODE_NDJSON_INVALID"
_INVALID_EVENT_CODE = "OPENCODE_EVENT_INVALID"
_MIXED_CODE = MIXED
_HOST = "opencode"
_DEFAULT_DEADLINE_MS = 4000


def _write(stdout: TextIO, payload: Mapping[str, object]) -> None:
    stdout.write(json.dumps(dict(payload), ensure_ascii=False))
    stdout.write("\n")
    flush = getattr(stdout, "flush", None)
    if callable(flush):
        flush()


def serve_ndjson_stream(
    stdin: TextIO,
    stdout: TextIO,
    *,
    bridge: OpenCodeOnlineBridge | None = None,
) -> int:
    """Serve the legacy explicit-test bridge until EOF.

    One request in, one response out.  ``bridge`` is created once when the
    caller does not pass one, so every line in the stream shares the same
    per-session detection and balance state -- that shared instance is what
    makes the ``permission/evaluate`` / ``tool/execute.before`` de-duplication
    observable across two separate lines.

    This path is fixed to test-only semantics.  A private v=2 frame is
    rejected with ``OPENCODE_V2_MIXED`` rather than being silently fed to the
    in-process bridge; production traffic must use :func:`main`.
    """

    active = bridge if bridge is not None else OpenCodeOnlineBridge()
    for line in stdin:
        if not line.strip():
            continue
        try:
            data = json.loads(line)
        except (json.JSONDecodeError, ValueError) as exc:
            _write(
                stdout,
                {
                    "ok": False,
                    "error_code": _INVALID_REQUEST_CODE,
                    "error": str(exc),
                },
            )
            continue
        if not isinstance(data, Mapping):
            _write(
                stdout,
                {
                    "ok": False,
                    "error_code": _INVALID_REQUEST_CODE,
                    "error": "each NDJSON line must be a JSON object",
                },
            )
            continue
        if "v" in data or ("request_id" in data and "scope" in data):
            _write(
                stdout,
                {
                    "ok": False,
                    "error_code": _MIXED_CODE,
                    "error": (
                        "versioned frames are served by main, not the "
                        "test-only bridge"
                    ),
                },
            )
            continue
        try:
            result = active.handle_event(data)
        except AgentAdapterContractError as exc:
            _write(
                stdout,
                {
                    "ok": False,
                    "error_code": exc.code,
                    "error": str(exc),
                },
            )
            continue
        except (TypeError, ValueError) as exc:
            # A payload that cannot even be parsed is reported per line; the
            # stream stays alive so a later legal event still runs.
            _write(
                stdout,
                {
                    "ok": False,
                    "error_code": _INVALID_EVENT_CODE,
                    "error": str(exc),
                },
            )
            continue
        _write(stdout, {"ok": True, "result": result})
    return 0


def bound_dispatch(
    bridge: OpenCodeOnlineBridge | None = None,
):
    """Bind one bridge's C32 dispatch for the approved runner.

    The runner calls ``serve_run(root, bindings, bound_dispatch(bridge))``
    once.  Each fact is then parsed and governed by
    :meth:`OpenCodeOnlineBridge.handle_bound`, which derives its policy,
    semantic bundle, ledger and audit sink from the C32 ``Binding`` rather
    than from this process.  The bridge therefore owns no decision that the
    C31 cell cannot replay.
    """

    active = bridge if bridge is not None else OpenCodeOnlineBridge()

    def dispatch(binding, event: Mapping[str, object]) -> Receipt:
        return active.handle_bound(binding, event)

    return dispatch


def _run_root() -> Path | None:
    """The run directory of the approved C32 runner, if configured."""

    for name in ("RQ4_NATIVE_ROOT", "RQ4_STATE_DIR"):
        value = os.environ.get(name)
        if isinstance(value, str) and value.strip():
            return Path(value).expanduser()
    return None


def _configure_utf8(stream: TextIO) -> None:
    reconfigure = getattr(stream, "reconfigure", None)
    if callable(reconfigure):
        try:
            reconfigure(encoding="utf-8", errors="strict")
        except (TypeError, ValueError, OSError):
            pass


def _submit_dispatch(
    root: Path,
):
    """Bind one v=2 fact to the C32 ``opencode`` run binding."""

    def dispatch(fact: Mapping[str, object]) -> Receipt:
        event = dict(fact)
        raw_deadline = event.pop("deadline_ms", _DEFAULT_DEADLINE_MS)
        if (
            isinstance(raw_deadline, bool)
            or not isinstance(raw_deadline, int)
            or raw_deadline <= 0
        ):
            timeout_ms = _DEFAULT_DEADLINE_MS
        else:
            timeout_ms = raw_deadline
        return submit(root, _HOST, event, timeout_ms=timeout_ms)

    return dispatch


def main() -> int:
    """Serve the production v=2 control plane until EOF.

    The process only forwards frames to the C32 run; it never constructs an
    ``OpenCodeOnlineBridge`` and therefore cannot become the session's sole
    owner of decisions or receipts.
    """

    _configure_utf8(sys.stdin)
    _configure_utf8(sys.stdout)
    root = _run_root()
    if root is None:
        return EXIT_CONFIG
    return serve_frames(
        sys.stdin,
        sys.stdout,
        host=_HOST,
        dispatch=_submit_dispatch(root),
    )


if __name__ == "__main__":
    raise SystemExit(main())
