"""Local NDJSON control-plane bridge for the DSH 0.2.3-alpha.3 plugin.

This module is deliberately *not* a network proxy.  It owns a single local
IPC boundary: the host plugin writes one JSON request per line on stdin and
reads one JSON response per line from stdout.  No LLM traffic is inspected,
intercepted, or forwarded here -- the plugin channel is the only contract.

Two entry points exist:

* :func:`main` is the production entry.  It serves the private v=2 frames
  defined by :mod:`src.harness.bridge_protocol` and routes every fact through
  the C32 native-session submit bound to the ``dsh`` run.  The bridge process
  owns no unique session state: a restart with the same hot owner replays the
  stored receipt and a lost owner is reported as an error instead of silently
  starting over.
* :func:`serve_ndjson_stream` is the original single-process explicit-test
  bridge.  It is kept for the adapter tests that inject a real
  ``DshOnlineBridge``; it never serves v=2 frames, so the two modes cannot be
  mixed in one stream.

DSH private v=2 event envelope::

    {"kind": "tool" | "terminal" | "lifecycle" | "ack",
     "name": "tools/pre-execute", ...}

``kind`` selects the frame class and ``name`` carries the native event name.
Only ``tool``/``terminal``/``lifecycle`` frames are native subscriptions; an
``ack`` frame is a private delivery receipt and is never turned into a native
event.  The shared framing layer (C35) validates the envelope, transport
epoch, per-producer sequence and receipt replay; this module adds only the
DSH event admission and the trusted identity binding.

Terminal snapshots keep ``isError`` and the source of ``content``/``error``/
``value``.  A refusal may still be followed by a post frame; that receipt is
forwarded and the adapter decides idempotently.  In-flight control is refused
unless an in-flight service is explicitly configured, and a tool-reported
live handle is never accepted as topology or exclusive proof.

Legacy response shapes (test-only path)::

    {"ok": true, "result": {...}}
    {"ok": false, "error_code": "...", "error": "..."}

Usage::

    py -3.13 -m src.harness.dsh_bridge

``RQ4_NATIVE_ROOT`` (or the older ``RQ4_STATE_DIR``) names the C32 run
directory.  ``RQ4_DSH_IN_FLIGHT`` enables the in-flight control service;
``RQ4_ABLATION_ARM`` still selects the policy arm for the legacy test bridge.
"""

from __future__ import annotations

import json
import os
import sys
from collections.abc import Callable, Mapping
from multiprocessing.connection import Client
from pathlib import Path
from typing import TextIO

from src.engine.agent_adapters.contracts import AgentAdapterContractError
from src.engine.agent_adapters.dsh import DshOnlineBridge
from src.harness.bridge_protocol import (
    EXIT_CONFIG,
    EXIT_GAP,
    EXIT_OK,
    PROTOCOL_VERSION,
    _HALF_FRAME,
    _UNDECODABLE,
    _ReadGap,
    _line_reader,
    serve_frames as _shared_serve_frames,
)
from src.harness.native_session import (
    InstrumentationFailed,
    _family,
    _recv,
    _send,
    submit,
)
from src.harness.receipt_store import Receipt
from src.harness.user_plugin.config import compute_pipe_address

try:
    from src.harness.user_plugin.judge_contracts import is_internal_judge_env
except ImportError:
    # Keep the bypass available when a bridge bundle omits the judge contracts.
    def is_internal_judge_env(environ: Mapping[str, str]) -> bool:
        if environ.get("TOKENGUARD_BYPASS", "").strip().lower() in {"1", "true", "yes", "on"}:
            return True
        if environ.get("TOKENGUARD_ROLE") == "semantic_judge":
            return True
        try:
            return int(environ.get("TOKENGUARD_JUDGE_DEPTH", "0")) >= 1
        except ValueError:
            return False


__all__ = [
    "EXIT_CONFIG",
    "EXIT_GAP",
    "EXIT_OK",
    "main",
    "serve_frames",
    "serve_ndjson_stream",
]

_INVALID_REQUEST_CODE = "DSH_NDJSON_INVALID"
_INVALID_EVENT_CODE = "DSH_EVENT_INVALID"
_MIXED_CODE = "DSH_V2_MIXED"
_HOST = "dsh"
_DEFAULT_DEADLINE_MS = 4000
_IN_FLIGHT_ENV = "RQ4_DSH_IN_FLIGHT"
_RUN_ID_ENV = "RQ4_RUN_ID"
_USER_PLUGIN_ENV = "TOKENGUARD_USER_PLUGIN"
_USER_CONFIG_PATH_ENV = "TOKENGUARD_CONFIG_PATH"
_USER_STATE_DIR_ENV = "TOKENGUARD_STATE_DIR"
_USER_PIPE_NAME_ENV = "TOKENGUARD_PIPE_NAME"
_PLUGIN_CONFIG_FILENAME = "plugin_config.json"

_ACK_STAGES = frozenset({"written", "host_applied", "model_visible"})
_TOOL_EVENTS = frozenset(
    {"tools/pre-execute", "tools/post-execute", "tools/in-flight"}
)
_TERMINAL_EVENTS = frozenset({"tools/result"})
_LIFECYCLE_EVENTS = frozenset(
    {
        "agent/pre-step",
        "agent/turn-end",
        "session/end",
        "user/message",
        "assistant/message",
    }
)
_FRAME_KINDS = frozenset({"tool", "terminal", "lifecycle", "ack"})

# The shared C35 envelope admits a closed native event set of its own, so a
# DSH kind is mapped onto a stable admitted name purely to cross the common
# transport gate.  The real decision is made on ``kind``/``name`` below.
_ADMITTED_EVENT = {
    "tool": "tool/execute.before",
    "terminal": "tool/execute.after",
    "lifecycle": "session/context",
    "ack": "session/context",
}
_DEFAULT_ADMITTED_EVENT = "session/context"


def _write(stdout: TextIO, payload: Mapping[str, object]) -> None:
    stdout.write(json.dumps(dict(payload), ensure_ascii=False))
    stdout.write("\n")
    flush = getattr(stdout, "flush", None)
    if callable(flush):
        flush()


def _non_blank(value: object) -> str | None:
    if isinstance(value, str) and value.strip():
        return value
    return None


def _admitted_name(kind: object) -> str:
    if isinstance(kind, str):
        return _ADMITTED_EVENT.get(kind, _DEFAULT_ADMITTED_EVENT)
    return _DEFAULT_ADMITTED_EVENT


def _normalize_line(line: str) -> str | None:
    """Shape one DSH v=2 line for the shared transport gate.

    A non-v=2 or malformed line is passed through untouched so the shared
    layer answers it exactly as before.  A DSH event object is copied and
    given an admitted ``event`` name; the original ``kind``/``name`` stay in
    the fact for this module's own admission.
    """

    if not line.strip():
        return None
    try:
        payload = json.loads(line)
    except (json.JSONDecodeError, ValueError):
        return line + "\n"
    if not isinstance(payload, Mapping):
        return line + "\n"
    if payload.get("v") != PROTOCOL_VERSION:
        return line + "\n"
    event = payload.get("event")
    if not isinstance(event, Mapping):
        return line + "\n"
    normalized = dict(payload)
    shaped = dict(event)
    shaped["event"] = _admitted_name(shaped.get("kind"))
    normalized["event"] = shaped
    return json.dumps(normalized, ensure_ascii=False) + "\n"


class _DshFrameStream:
    """Decode the raw stream and hand the shared gate normalized lines."""

    def __init__(self, source: TextIO) -> None:
        self._lines = _line_reader(source)

    def readline(self, size: int = -1) -> str:
        while True:
            try:
                item = next(self._lines)
            except StopIteration:
                return ""
            if item is _HALF_FRAME:
                # A torn final frame is a transport gap, not a delivery.
                raise _ReadGap("torn final DSH frame")
            if item is _UNDECODABLE:
                # Undecodable bytes stay a per-frame, unclaimable error.
                return '{"v": 2}\n'
            if not isinstance(item, str):
                return ""
            normalized = _normalize_line(item)
            if normalized is None:
                continue
            return normalized


def _remap_line(text: str) -> str:
    """Rename the shared transport's stable codes to their DSH spelling."""

    try:
        payload = json.loads(text)
    except (json.JSONDecodeError, ValueError):
        return text
    if not isinstance(payload, dict):
        return text
    code = payload.get("error_code")
    if isinstance(code, str) and code.startswith("OPENCODE_"):
        payload["error_code"] = "DSH_" + code[len("OPENCODE_") :]
        return json.dumps(payload, ensure_ascii=False) + "\n"
    return text


class _DshResponseStream:
    """Rewrite transport error codes while preserving gap detection."""

    def __init__(self, sink: TextIO) -> None:
        self._sink = sink

    def write(self, text: str) -> int:
        remapped = _remap_line(text)
        written = self._sink.write(remapped)
        if isinstance(written, int) and written == len(remapped):
            return len(text)
        return written

    def flush(self) -> None:
        flush = getattr(self._sink, "flush", None)
        if callable(flush):
            flush()


def _require(
    condition: bool, code: str, detail: str = ""
) -> None:
    if not condition:
        raise AgentAdapterContractError(code, detail)


def _require_call_id(routed: dict[str, object]) -> None:
    _require(
        _non_blank(routed.get("call_id")) is not None,
        "DSH_CALL_ID_REQUIRED",
        "tool and terminal frames need a call id",
    )


def _map_output_fields(routed: dict[str, object]) -> None:
    """Carry a tool/terminal failure onto the adapter's own field names."""

    is_error = routed.get("isError")
    if isinstance(is_error, bool) and "is_error" not in routed:
        routed["is_error"] = is_error
    if "tool_output" not in routed:
        for key in ("content", "error", "value"):
            if key in routed and routed[key] is not None:
                routed["tool_output"] = routed[key]
                routed.setdefault("source_ref", key)
                break


def _map_terminal_snapshot(routed: dict[str, object]) -> None:
    """Keep ``isError`` plus the source reference of the terminal value."""

    is_error = routed.get("isError")
    _require(
        isinstance(is_error, bool),
        "DSH_TERMINAL_INVALID",
        "terminal snapshot needs a boolean isError",
    )
    source = None
    value: object = None
    for key in ("content", "error", "value"):
        if key in routed and routed[key] is not None:
            source = key
            value = routed[key]
            break
    _require(
        source is not None,
        "DSH_TERMINAL_INVALID",
        "terminal snapshot has no content, error or value",
    )
    routed["is_error"] = is_error
    routed["tool_output"] = value
    routed["source_ref"] = source


def _ack_routed(routed: dict[str, object]) -> dict[str, object]:
    for field in ("delivery_id", "stage", "evidence_id"):
        _require(
            _non_blank(routed.get(field)) is not None,
            "DSH_ACK_INVALID",
            f"ack frame needs {field}",
        )
    _require(
        routed.get("stage") in _ACK_STAGES,
        "DSH_ACK_INVALID",
        "unknown ack stage",
    )
    routed.pop("name", None)
    return routed


def _route_frame(
    fact: Mapping[str, object], *, allow_in_flight: bool
) -> dict[str, object]:
    """Admit one shared-v2 fact as a DSH frame.

    Raises :class:`AgentAdapterContractError` with a stable DSH code before
    anything reaches the adapter or the C32 runner.
    """

    _require(isinstance(fact, Mapping), "DSH_EVENT_INVALID")
    kind = fact.get("kind")
    _require(
        isinstance(kind, str) and kind in _FRAME_KINDS,
        "DSH_EVENT_KIND_INVALID",
        "unknown DSH frame kind",
    )
    _require(
        _non_blank(fact.get("actor")) is not None,
        "DSH_ACTOR_REQUIRED",
        "frame scope has no actor",
    )
    routed = {
        key: value for key, value in dict(fact).items() if key != "event"
    }
    if kind == "ack":
        return _ack_routed(routed)

    name = _non_blank(fact.get("name"))
    _require(
        name is not None,
        "DSH_EVENT_INVALID",
        "frame has no native event name",
    )
    if kind == "tool":
        _require(
            name in _TOOL_EVENTS,
            "DSH_UNKNOWN_EVENT",
            f"{name!r} is not a DSH tool event",
        )
        _require_call_id(routed)
        if name == "tools/in-flight":
            _require(
                allow_in_flight,
                "DSH_IN_FLIGHT_UNAVAILABLE",
                "no in-flight service is configured",
            )
        _map_output_fields(routed)
    elif kind == "terminal":
        _require(
            name in _TERMINAL_EVENTS,
            "DSH_UNKNOWN_EVENT",
            f"{name!r} is not a DSH terminal event",
        )
        _require_call_id(routed)
        _map_terminal_snapshot(routed)
    else:
        _require(
            name in _LIFECYCLE_EVENTS,
            "DSH_UNKNOWN_EVENT",
            f"{name!r} is not a DSH lifecycle event",
        )
        _map_output_fields(routed)

    routed["event"] = name
    return routed


def _validating_dispatch(
    dispatch: Callable[[Mapping[str, object]], Receipt],
    *,
    allow_in_flight: bool,
):
    def wrapped(fact: Mapping[str, object]) -> Receipt:
        routed = _route_frame(fact, allow_in_flight=allow_in_flight)
        return dispatch(routed)

    return wrapped


def serve_frames(
    stdin: TextIO,
    stdout: TextIO,
    *,
    host: str,
    dispatch: Callable[[Mapping[str, object]], Receipt],
    allow_in_flight: bool = False,
) -> int:
    """Serve the production v=2 DSH control plane until EOF.

    The envelope, transport epoch, per-producer sequence and receipt replay
    are the shared C35 rules.  Only the closed DSH event admission and the
    in-flight capability switch live here.  ``allow_in_flight`` defaults to
    ``False`` so an unconfigured bridge refuses to emit cancellation control.
    """

    if not isinstance(host, str) or not host.strip():
        return EXIT_CONFIG
    if not callable(dispatch):
        return EXIT_CONFIG
    return _shared_serve_frames(
        _DshFrameStream(stdin),
        _DshResponseStream(stdout),
        host=host,
        dispatch=_validating_dispatch(
            dispatch, allow_in_flight=allow_in_flight
        ),
    )


def serve_ndjson_stream(
    stdin: TextIO,
    stdout: TextIO,
    *,
    bridge: DshOnlineBridge | None = None,
) -> int:
    """Serve the legacy explicit-test bridge until EOF.

    One request in, one response out.  ``bridge`` is created once when the
    caller does not pass one, so every line in the stream shares the same
    per-session detection and balance state -- that shared instance is what
    makes the ``tools/post-execute`` / ``tools/result`` terminal
    de-duplication observable across two separate lines.

    This path is fixed to test-only semantics.  A private v=2 frame is
    rejected with ``DSH_V2_MIXED`` rather than being silently fed to the
    in-process bridge; production traffic must use :func:`main`.
    """

    active = bridge if bridge is not None else DshOnlineBridge()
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


def _in_flight_enabled() -> bool:
    value = os.environ.get(_IN_FLIGHT_ENV)
    if not isinstance(value, str):
        return False
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _env_non_blank(name: str) -> str | None:
    value = os.environ.get(name)
    if isinstance(value, str) and value.strip():
        return value.strip()
    return None


def _user_plugin_enabled() -> bool:
    value = os.environ.get(_USER_PLUGIN_ENV)
    if not isinstance(value, str):
        return False
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _user_config_path() -> Path:
    explicit = _env_non_blank(_USER_CONFIG_PATH_ENV)
    if explicit is not None:
        return Path(explicit).expanduser()
    state_dir = _env_non_blank(_USER_STATE_DIR_ENV)
    base = (
        Path(state_dir).expanduser()
        if state_dir is not None
        else Path.home() / ".tokenguard"
    )
    return base / _PLUGIN_CONFIG_FILENAME


def _load_user_plugin_config() -> dict[str, object] | None:
    path = _user_config_path()
    try:
        raw = path.read_text(encoding="utf-8")
        data = json.loads(raw)
    except (OSError, ValueError, TypeError):
        return None
    if not isinstance(data, Mapping):
        return None
    return dict(data)


def _normalize_deadline_ms(raw_deadline: object) -> int:
    if (
        isinstance(raw_deadline, bool)
        or not isinstance(raw_deadline, int)
        or raw_deadline <= 0
    ):
        return _DEFAULT_DEADLINE_MS
    return raw_deadline


def _submit_to_address(
    address: str,
    host: str,
    event: Mapping[str, object],
    *,
    timeout_ms: int,
) -> Receipt:
    """Send one event to an explicit pipe/socket address with bounded timeout."""

    if not isinstance(host, str) or not host:
        raise InstrumentationFailed("invalid_payload")
    if not isinstance(event, Mapping):
        raise InstrumentationFailed("invalid_payload")
    if (
        isinstance(timeout_ms, bool)
        or not isinstance(timeout_ms, int)
        or timeout_ms <= 0
    ):
        raise InstrumentationFailed("instrumentation_failed")
    try:
        connection = Client(address, family=_family())
    except Exception as exc:  # noqa: BLE001 - any connect failure is neutral
        raise InstrumentationFailed("instrumentation_failed") from exc
    try:
        _send(connection, {"host": host, "event": dict(event)})
        if not connection.poll(timeout_ms / 1000.0):
            raise InstrumentationFailed("instrumentation_failed")
        response = _recv(connection)
    except InstrumentationFailed:
        raise
    except Exception as exc:  # noqa: BLE001
        raise InstrumentationFailed("instrumentation_failed") from exc
    finally:
        try:
            connection.close()
        except OSError:
            pass
    error = response.get("error")
    if isinstance(error, str) and error:
        raise InstrumentationFailed(error)
    body = response.get("body")
    if not isinstance(body, Mapping):
        raise InstrumentationFailed("invalid_response")
    delivery_ids = response.get("delivery_ids")
    written_delivery_ids: tuple[str, ...] | None = None
    if "written_delivery_ids" in response:
        written_ids = response.get("written_delivery_ids")
        if isinstance(written_ids, (list, tuple)) and all(
            isinstance(item, str) and item for item in written_ids
        ):
            written_delivery_ids = tuple(written_ids)
        else:
            written_delivery_ids = ()
    raw_texts = response.get("delivery_texts")
    delivery_texts: dict[str, str] | None = None
    if isinstance(raw_texts, Mapping) and all(
        isinstance(key, str)
        and key
        and isinstance(value, str)
        and value
        for key, value in raw_texts.items()
    ):
        delivery_texts = {key: value for key, value in raw_texts.items()}
    return Receipt(
        seq=int(response.get("seq") or 0),
        body=dict(body),
        delivery_ids=tuple(
            item for item in (delivery_ids or ()) if isinstance(item, str)
        ),
        written_delivery_ids=written_delivery_ids,
        delivery_texts=delivery_texts,
    )


def _address_dispatch(address: str):
    """Bind one admitted v=2 fact to an explicit daemon pipe/socket address."""

    def dispatch(fact: Mapping[str, object]) -> Receipt:
        event = dict(fact)
        timeout_ms = _normalize_deadline_ms(
            event.get("deadline_ms", _DEFAULT_DEADLINE_MS)
        )
        return _submit_to_address(
            address, _HOST, event, timeout_ms=timeout_ms
        )

    return dispatch


def _passthrough_dispatch():
    """Neutral pass-through when user plugin mode is off: no daemon calls."""

    def dispatch(fact: Mapping[str, object]) -> Receipt:
        if fact.get("event") == "tools/pre-execute":
            return Receipt(
                seq=0, body={"decision": "allow"}, delivery_ids=()
            )
        return Receipt(seq=0, body={}, delivery_ids=())

    return dispatch


def _submit_dispatch(root: Path):
    """Bind one admitted v=2 fact to the C32 ``dsh`` run binding."""

    def dispatch(fact: Mapping[str, object]) -> Receipt:
        event = dict(fact)
        timeout_ms = _normalize_deadline_ms(
            event.get("deadline_ms", _DEFAULT_DEADLINE_MS)
        )
        return submit(root, _HOST, event, timeout_ms=timeout_ms)

    return dispatch


def _user_plugin_dispatch() -> Callable[[Mapping[str, object]], Receipt] | None:
    cfg = _load_user_plugin_config()
    if cfg is None:
        return None
    raw_mode = cfg.get("mode")
    if isinstance(raw_mode, str) and raw_mode.strip().lower() == "off":
        return _passthrough_dispatch()
    hosts_enabled = cfg.get("hosts_enabled")
    if isinstance(hosts_enabled, list) and _HOST not in hosts_enabled:
        return _passthrough_dispatch()
    raw_pipe = cfg.get("pipe_name")
    pipe_name = (
        raw_pipe.strip()
        if isinstance(raw_pipe, str) and raw_pipe.strip()
        else _env_non_blank(_USER_PIPE_NAME_ENV)
    )
    raw_state = cfg.get("state_dir")
    state_dir_str = (
        raw_state.strip()
        if isinstance(raw_state, str) and raw_state.strip()
        else _env_non_blank(_USER_STATE_DIR_ENV)
    )
    if state_dir_str is None and pipe_name is None:
        return None
    state_path = (
        Path(state_dir_str).expanduser()
        if state_dir_str is not None
        else None
    )
    if pipe_name is not None:
        return _address_dispatch(pipe_name)
    assert state_path is not None
    return _address_dispatch(compute_pipe_address(state_path))


def main() -> int:
    """Serve the production v=2 control plane until EOF.

    The process only forwards admitted frames to the C32 run; it never
    constructs a ``DshOnlineBridge`` and therefore cannot become the
    session's sole owner of decisions or receipts.
    """

    if is_internal_judge_env(os.environ):
        _write(sys.stdout, {})
        return EXIT_OK

    _configure_utf8(sys.stdin)
    _configure_utf8(sys.stdout)
    root = _run_root()
    in_rq4 = _env_non_blank(_RUN_ID_ENV) is not None
    if in_rq4:
        if root is None:
            return EXIT_CONFIG
        dispatch = _submit_dispatch(root)
    elif root is None or _user_plugin_enabled():
        dispatch = _user_plugin_dispatch()
        if dispatch is None:
            return EXIT_CONFIG
    else:
        dispatch = _submit_dispatch(root)
    return serve_frames(
        sys.stdin,
        sys.stdout,
        host=_HOST,
        dispatch=dispatch,
        allow_in_flight=_in_flight_enabled(),
    )


if __name__ == "__main__":
    raise SystemExit(main())
