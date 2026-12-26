"""Versioned NDJSON framing for the OpenCode V2 plugin IPC (C35 / AD26).

The bridge is a local control plane, not a proxy.  The plugin writes one
JSON frame per line on stdin and reads exactly one correlated JSON line per
frame from stdout.  This module owns the envelope, the framing and the
per-producer sequencing; it never governs an event itself.  A caller passes
``dispatch`` -- in production the C32 native-session submit bound to the
``opencode`` run -- and that dispatch must return a C31
:class:`~src.harness.receipt_store.Receipt`.

Private v=2 request::

    {"v": 2, "epoch": 3, "request_id": "r-1", "seq": 7,
     "event_id": "e-1", "scope": {...}, "event": {...},
     "deadline_ms": 4000}

``epoch`` is the transport generation and stays separate from the task
``generation`` carried in ``scope``.  ``seq`` is the IPC sequence of one
producer / generation / session and is independent of the C31 transaction
sequence.  Identity is only shape-checked here; the C32 runner performs the
authoritative binding lookup.

Responses::

    {"v": 2, "epoch": 3, "request_id": "r-1", "ok": true,
     "result": {...}, "delivery_ids": [...]}
    {"v": 2, "epoch": 3, "request_id": "r-1", "ok": false,
     "error_code": "stable_code", "error": "..."}

A line whose correlation cannot be restored gets an unclaimable error frame
that never echoes the original text.  A short write, a broken pipe and a
half frame at EOF are transport gaps: they stop the loop with a non-zero
exit code and are never reported as a host delivery.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field
from typing import TextIO

from src.engine.agent_adapters.opencode import (
    OPENCODE_V1_FORBIDDEN_EVENTS,
    OPENCODE_V2_EVENTS,
)
from src.harness.receipt_store import Receipt

__all__ = [
    "DISPATCH_FAILED",
    "EVENT_ID_CONFLICT",
    "EXIT_CONFIG",
    "EXIT_GAP",
    "EXIT_OK",
    "INVALID",
    "MIXED",
    "PROTOCOL_VERSION",
    "SCOPE_INVALID",
    "SCOPE_MISMATCH",
    "SEQ_CONFLICT",
    "STALE_EPOCH",
    "UNCLAIMABLE",
    "UNKNOWN_EVENT",
    "UNKNOWN_VERSION",
    "V1_UNSUPPORTED",
    "serve_frames",
]

PROTOCOL_VERSION = 2

EXIT_OK = 0
EXIT_GAP = 1
EXIT_CONFIG = 2

# Stable error codes.  ``V1_UNSUPPORTED`` deliberately keeps the legacy
# spelling: the retired dot-separated events must stay explicitly rejected.
UNCLAIMABLE = "OPENCODE_V2_UNCLAIMABLE"
INVALID = "OPENCODE_V2_INVALID"
UNKNOWN_VERSION = "OPENCODE_V2_UNKNOWN_VERSION"
UNKNOWN_EVENT = "OPENCODE_V2_UNKNOWN_EVENT"
V1_UNSUPPORTED = "OPENCODE_V1_UNSUPPORTED"
SCOPE_INVALID = "OPENCODE_V2_SCOPE_INVALID"
SCOPE_MISMATCH = "OPENCODE_V2_SCOPE_MISMATCH"
SEQ_CONFLICT = "OPENCODE_V2_SEQ_CONFLICT"
EVENT_ID_CONFLICT = "OPENCODE_V2_EVENT_ID_CONFLICT"
STALE_EPOCH = "OPENCODE_V2_STALE_EPOCH"
DISPATCH_FAILED = "OPENCODE_V2_DISPATCH_FAILED"
MIXED = "OPENCODE_V2_MIXED"

_HALF_FRAME = object()
_UNDECODABLE = object()


class _ReadGap(RuntimeError):
    """The stdin side disappeared or switched representation mid-stream."""


@dataclass(frozen=True)
class _Scope:
    run: str
    session: str
    actor: str | None
    generation: int
    producer: str

    @property
    def cell(self) -> tuple[str, str, str, int]:
        return (self.run, self.session, self.actor or "", self.generation)


@dataclass
class _ProducerState:
    last_seq: int = 0
    last_request_id: str = ""
    last_event_id: str = ""
    last_digest: str = ""
    last_epoch: int = 0


@dataclass
class _ServeState:
    producers: dict[tuple[str, int, str], _ProducerState] = field(
        default_factory=dict
    )
    # ``event_id`` is unique inside one C31 cell, so the in-stream replay
    # cache is keyed by the cell identity rather than by producer.
    receipts: dict[
        tuple[tuple[str, str, str, int], str], tuple[str, Receipt]
    ] = field(default_factory=dict)


def _text(value: object) -> str | None:
    if isinstance(value, str) and value.strip():
        return value
    return None


def _positive_int(value: object) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        return None
    return value


def _non_negative_int(value: object) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value


def _canonical(value: object) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )


def _digest(event: Mapping[str, object]) -> str:
    return hashlib.sha256(
        _canonical(dict(event)).encode("utf-8")
    ).hexdigest()


def _line_reader(stream: TextIO) -> Iterator[object]:
    """Yield decoded lines, ``_HALF_FRAME`` at a torn EOF or ``_UNDECODABLE``.

    Both text and byte streams are accepted.  A byte stream is split on the
    raw newline before UTF-8 decoding, so a codepoint can span chunks without
    corrupting the frame; a text stream is accumulated the same way so a
    half-packet is completed by the next ``readline``.
    """

    byte_mode: bool | None = None
    text_buffer = ""
    byte_buffer = b""
    while True:
        try:
            chunk = stream.readline()
        except (UnicodeDecodeError, ValueError) as exc:
            # A text decoder that already failed cannot resume cleanly, so
            # this is a transport gap rather than a per-line error.
            raise _ReadGap(str(exc)) from exc
        except OSError as exc:
            raise _ReadGap(str(exc)) from exc
        if not chunk:
            break
        if isinstance(chunk, (bytes, bytearray)):
            if byte_mode is False:
                raise _ReadGap("stream representation changed")
            byte_mode = True
            byte_buffer += bytes(chunk)
            while b"\n" in byte_buffer:
                raw, byte_buffer = byte_buffer.split(b"\n", 1)
                try:
                    yield raw.decode("utf-8", errors="strict")
                except UnicodeDecodeError:
                    yield _UNDECODABLE
        else:
            if byte_mode is True:
                raise _ReadGap("stream representation changed")
            byte_mode = False
            text_buffer += chunk
            while "\n" in text_buffer:
                line, text_buffer = text_buffer.split("\n", 1)
                yield line
    if byte_mode is True:
        if byte_buffer.strip():
            yield _HALF_FRAME
    elif text_buffer.strip():
        yield _HALF_FRAME


def _write(stdout: TextIO, payload: Mapping[str, object]) -> bool:
    """Write one complete line and flush; ``False`` means a transport gap."""

    text = json.dumps(dict(payload), ensure_ascii=False) + "\n"
    try:
        written = stdout.write(text)
        flush = getattr(stdout, "flush", None)
        if callable(flush):
            flush()
    except Exception:  # noqa: BLE001 - a dead stdout must not crash the bridge
        return False
    if isinstance(written, int) and written != len(text):
        return False
    return True


def _correlation(payload: Mapping[str, object]) -> dict[str, object]:
    """Only fields that can be restored without echoing the original line."""

    correlation: dict[str, object] = {"v": PROTOCOL_VERSION}
    epoch = _positive_int(payload.get("epoch"))
    if epoch is not None:
        correlation["epoch"] = epoch
    request_id = _text(payload.get("request_id"))
    if request_id is not None:
        correlation["request_id"] = request_id
    return correlation


def _unclaimable() -> dict[str, object]:
    return {
        "v": PROTOCOL_VERSION,
        "ok": False,
        "error_code": UNCLAIMABLE,
        "error": "frame cannot be correlated",
    }


def _error(
    payload: Mapping[str, object],
    code: str,
    message: str,
) -> dict[str, object]:
    frame = _correlation(payload)
    frame["ok"] = False
    frame["error_code"] = code
    frame["error"] = message
    return frame


def _success(
    epoch: int,
    request_id: str,
    receipt: Receipt,
) -> dict[str, object]:
    delivery_ids = [
        item
        for item in receipt.delivery_ids
        if isinstance(item, str) and item
    ]
    frame: dict[str, object] = {
        "v": PROTOCOL_VERSION,
        "epoch": epoch,
        "request_id": request_id,
        "ok": True,
        "result": dict(receipt.body),
        "delivery_ids": delivery_ids,
    }
    raw_written = getattr(receipt, "written_delivery_ids", None)
    if isinstance(raw_written, (tuple, list)) and all(
        isinstance(item, str) and item for item in raw_written
    ):
        frame["written_delivery_ids"] = list(raw_written)
    raw_texts = getattr(receipt, "delivery_texts", None)
    if isinstance(raw_texts, Mapping):
        texts = {
            key: value
            for key, value in raw_texts.items()
            if isinstance(key, str)
            and key
            and isinstance(value, str)
            and value.strip()
        }
        if texts:
            frame["delivery_texts"] = texts
    return frame


def _parse_scope(
    raw: object, host: str
) -> _Scope | None:
    if not isinstance(raw, Mapping):
        return None
    run = _text(raw.get("run")) or _text(raw.get("run_id"))
    session = _text(raw.get("session")) or _text(raw.get("session_id"))
    if run is None or session is None:
        return None
    generation_raw = raw.get("generation", 0)
    generation = _non_negative_int(generation_raw)
    if generation is None:
        return None
    actor = raw.get("actor")
    if actor is not None and _text(actor) is None:
        return None
    producer = _text(raw.get("producer"))
    return _Scope(
        run=run,
        session=session,
        actor=_text(actor),
        generation=generation,
        producer=producer or _text(actor) or host,
    )


def _event_name(event: Mapping[str, object]) -> str | None:
    for key in ("event", "event_name", "type"):
        name = _text(event.get(key))
        if name is not None:
            return name
    return None


def _event_rejection(name: str) -> str | None:
    if name in OPENCODE_V1_FORBIDDEN_EVENTS or (
        "/" not in name and "." in name
    ):
        # The explicit V1 hard gate is intentionally unchanged.
        return V1_UNSUPPORTED
    if name not in OPENCODE_V2_EVENTS:
        return UNKNOWN_EVENT
    return None


def _stable_reason(exc: BaseException) -> str | None:
    # ``InstrumentationFailed`` carries a generic class-level ``code`` and the
    # specific cause in ``reason``; the reason is the useful stable code.
    for attribute in ("reason", "code"):
        value = getattr(exc, attribute, None)
        if isinstance(value, str) and value.strip():
            return value
    return None


def _commit(
    state: _ProducerState,
    *,
    seq: int,
    request_id: str,
    event_id: str,
    digest: str,
    epoch: int,
) -> None:
    state.last_seq = seq
    state.last_request_id = request_id
    state.last_event_id = event_id
    state.last_digest = digest
    if epoch > state.last_epoch:
        state.last_epoch = epoch


def _handle_frame(
    line: str,
    state: _ServeState,
    host: str,
    dispatch: Callable[[Mapping[str, object]], Receipt],
    stdout: TextIO,
) -> bool:
    try:
        payload = json.loads(line)
    except (json.JSONDecodeError, ValueError):
        return _write(stdout, _unclaimable())
    if not isinstance(payload, Mapping):
        return _write(stdout, _unclaimable())
    return _handle_payload(payload, state, host, dispatch, stdout)


def _handle_payload(
    payload: Mapping[str, object],
    state: _ServeState,
    host: str,
    dispatch: Callable[[Mapping[str, object]], Receipt],
    stdout: TextIO,
) -> bool:
    # Without a request id nothing can be attributed, so the reply must not
    # pretend to answer any particular request.
    request_id = _text(payload.get("request_id"))
    if request_id is None:
        return _write(stdout, _unclaimable())

    version = payload.get("v")
    if isinstance(version, bool) or not isinstance(version, int) or (
        version != PROTOCOL_VERSION
    ):
        return _write(
            stdout,
            _error(
                payload,
                UNKNOWN_VERSION,
                "only the private v=2 frame is accepted",
            ),
        )

    epoch = _positive_int(payload.get("epoch"))
    seq = _positive_int(payload.get("seq"))
    event_id = _text(payload.get("event_id"))
    deadline_ms = _positive_int(payload.get("deadline_ms"))
    scope_raw = payload.get("scope")
    event_raw = payload.get("event")
    if (
        epoch is None
        or seq is None
        or event_id is None
        or deadline_ms is None
        or not isinstance(scope_raw, Mapping)
        or not isinstance(event_raw, Mapping)
    ):
        return _write(
            stdout,
            _error(payload, INVALID, "invalid v2 request envelope"),
        )

    scope = _parse_scope(scope_raw, host)
    if scope is None:
        return _write(
            stdout,
            _error(payload, SCOPE_INVALID, "scope needs a run and a session"),
        )

    event = dict(event_raw)
    event_session = event.get("session_id")
    if event_session is not None and event_session != scope.session:
        return _write(
            stdout,
            _error(
                payload,
                SCOPE_MISMATCH,
                "event session does not match the scope session",
            ),
        )
    event_run = event.get("run_id")
    if event_run is not None and event_run != scope.run:
        return _write(
            stdout,
            _error(
                payload,
                SCOPE_MISMATCH,
                "event run does not match the scope run",
            ),
        )

    name = _event_name(event)
    if name is None:
        return _write(
            stdout,
            _error(payload, INVALID, "event has no event name"),
        )
    rejection = _event_rejection(name)
    if rejection is not None:
        return _write(
            stdout,
            _error(payload, rejection, "event name is not allowed"),
        )

    digest = _digest(event)
    producer_key = (scope.producer, scope.generation, scope.session)
    producer = state.producers.setdefault(producer_key, _ProducerState())

    if producer.last_epoch and epoch < producer.last_epoch:
        return _write(
            stdout,
            _error(payload, STALE_EPOCH, "epoch is older than the last frame"),
        )
    if seq < producer.last_seq:
        return _write(
            stdout,
            _error(payload, SEQ_CONFLICT, "IPC sequence moved backwards"),
        )
    if seq == producer.last_seq and not (
        request_id == producer.last_request_id
        and event_id == producer.last_event_id
        and digest == producer.last_digest
    ):
        return _write(
            stdout,
            _error(
                payload,
                SEQ_CONFLICT,
                "IPC sequence was reused by another request",
            ),
        )

    seen_key = (scope.cell, event_id)
    cached = state.receipts.get(seen_key)
    if cached is not None:
        cached_digest, receipt = cached
        if cached_digest != digest:
            return _write(
                stdout,
                _error(
                    payload,
                    EVENT_ID_CONFLICT,
                    "event id was already committed with another digest",
                ),
            )
        _commit(
            producer,
            seq=seq,
            request_id=request_id,
            event_id=event_id,
            digest=digest,
            epoch=epoch,
        )
        return _write(stdout, _success(epoch, request_id, receipt))

    fact = dict(event)
    fact["event_id"] = event_id
    fact["digest"] = digest
    fact["epoch"] = epoch
    fact["deadline_ms"] = deadline_ms
    fact["run_id"] = scope.run
    fact["session_id"] = scope.session
    fact["generation"] = scope.generation
    if scope.actor is not None:
        fact["actor"] = scope.actor

    try:
        receipt = dispatch(fact)
    except Exception as exc:  # noqa: BLE001 - dispatch never kills the stream
        code = _stable_reason(exc) or DISPATCH_FAILED
        return _write(stdout, _error(payload, code, "dispatch failed"))

    if (
        not isinstance(receipt, Receipt)
        or not receipt.valid
        or not isinstance(receipt.body, Mapping)
        or not all(
            isinstance(item, str) and item
            for item in receipt.delivery_ids
        )
    ):
        return _write(
            stdout,
            _error(
                payload,
                DISPATCH_FAILED,
                "dispatch returned an invalid receipt",
            ),
        )

    _commit(
        producer,
        seq=seq,
        request_id=request_id,
        event_id=event_id,
        digest=digest,
        epoch=epoch,
    )
    state.receipts[seen_key] = (digest, receipt)
    return _write(stdout, _success(epoch, request_id, receipt))


def serve_frames(
    stdin: TextIO,
    stdout: TextIO,
    *,
    host: str,
    dispatch: Callable[[Mapping[str, object]], Receipt],
) -> int:
    """Serve one private v=2 NDJSON stream until EOF.

    Returns ``EXIT_OK`` for a clean stream, ``EXIT_GAP`` when a short write,
    broken pipe or half frame ended the transport, and ``EXIT_CONFIG`` when
    the caller supplied no usable host or dispatch.  Per-frame protocol
    errors answer one error line and keep the stream alive.
    """

    if not isinstance(host, str) or not host.strip():
        return EXIT_CONFIG
    if not callable(dispatch):
        return EXIT_CONFIG

    state = _ServeState()
    try:
        for line in _line_reader(stdin):
            if line is _HALF_FRAME:
                return EXIT_GAP
            if line is _UNDECODABLE:
                if not _write(stdout, _unclaimable()):
                    return EXIT_GAP
                continue
            if not isinstance(line, str) or not line.strip():
                continue
            if not _handle_frame(line, state, host, dispatch, stdout):
                return EXIT_GAP
    except _ReadGap:
        return EXIT_GAP
    return EXIT_OK
