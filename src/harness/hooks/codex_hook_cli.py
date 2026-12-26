"""Stdio entry point for Codex 0.160.0 native hooks.

Codex invokes one fresh process per hook event and reads one JSON object from
stdout.  This module owns only that boundary: it parses stdin, hands the
payload to the approved C32 runner when one is reachable, and writes the
rendered output.  Empty input, malformed JSON and non-object JSON fail open
with ``{}`` so an instrumentation fault can never block the host.

``RQ4_STATE_DIR`` names the runner's run directory; ``RQ4_ABLATION_ARM``
selects a policy arm.  When no runner is reachable the host keeps its own
native permission and the hook writes a neutral ``{}``.

Usage::

    echo '{"hook_event_name":"PreToolUse","session_id":"s1", ...}' \\
        | py -3.13 -m src.harness.hooks.codex_hook_cli
"""

from __future__ import annotations

import hashlib
import json
import os
import struct
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from multiprocessing.connection import Client
from pathlib import Path
from typing import TextIO

__all__ = ["main", "run_codex_hook"]

_WIRE_MAX_FRAME = 8 * 1024 * 1024
_WIRE_SOCKET_NAME = "native_session.sock"
_WIRE_POSIX_SOCKET_PATH_LIMIT = 96


class InstrumentationFailed(RuntimeError):
    """Lightweight wire-level instrumentation failure (stdlib-only cold start)."""

    code = "instrumentation_failed"

    def __init__(self, reason: str = "instrumentation_failed") -> None:
        self.reason = reason
        super().__init__(reason)


@dataclass(frozen=True)
class _WireReceipt:
    seq: int
    body: dict
    delivery_ids: tuple[str, ...] = ()
    valid: bool = True
    written_delivery_ids: tuple[str, ...] | None = None
    delivery_texts: dict[str, str] | None = None


def _wire_address_for(root: Path) -> str:
    root = root if isinstance(root, Path) else Path(root)
    resolved = root.resolve()
    if os.name == "nt":
        digest = hashlib.sha256(str(resolved).encode("utf-8")).hexdigest()[:24]
        return rf"\\.\pipe\rq4-native-{digest}"
    candidate = str(resolved / _WIRE_SOCKET_NAME)
    if len(candidate.encode("utf-8")) <= _WIRE_POSIX_SOCKET_PATH_LIMIT:
        root.mkdir(parents=True, exist_ok=True)
        return candidate
    digest = hashlib.sha256(str(resolved).encode("utf-8")).hexdigest()[:24]
    return f"/tmp/rq4-{digest}.sock"


def submit(
    root: Path,
    host: str,
    event: Mapping[str, object],
    *,
    timeout_ms: int,
):
    """Pure-stdlib C32 wire client; delegates to native_session when already loaded."""

    native_mod = sys.modules.get("src.harness.native_session")
    if native_mod is not None:
        return native_mod.submit(root, host, event, timeout_ms=timeout_ms)

    if not isinstance(host, str) or not host or not isinstance(event, Mapping):
        raise InstrumentationFailed("invalid_payload")
    if isinstance(timeout_ms, bool) or not isinstance(timeout_ms, int) or timeout_ms <= 0:
        raise InstrumentationFailed("instrumentation_failed")
    family = "AF_PIPE" if os.name == "nt" else "AF_UNIX"
    try:
        conn = Client(_wire_address_for(root), family=family)
    except Exception as exc:  # noqa: BLE001
        raise InstrumentationFailed("instrumentation_failed") from exc
    try:
        body_bytes = json.dumps(
            {"host": host, "event": dict(event)},
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            default=str,
        ).encode("utf-8")
        if len(body_bytes) > _WIRE_MAX_FRAME:
            raise InstrumentationFailed("frame_too_large")
        conn.send_bytes(struct.pack(">I", len(body_bytes)) + body_bytes)
        if not conn.poll(timeout_ms / 1000.0):
            raise InstrumentationFailed("instrumentation_failed")
        frame = conn.recv_bytes()
        if len(frame) < 4:
            raise InstrumentationFailed("short_frame")
        length = struct.unpack(">I", frame[:4])[0]
        if length != len(frame) - 4 or length > _WIRE_MAX_FRAME:
            raise InstrumentationFailed("bad_frame")
        response = json.loads(frame[4:].decode("utf-8"))
        if not isinstance(response, Mapping):
            raise InstrumentationFailed("invalid_response")
    except InstrumentationFailed:
        raise
    except Exception as exc:  # noqa: BLE001
        raise InstrumentationFailed("instrumentation_failed") from exc
    finally:
        try:
            conn.close()
        except OSError:
            pass
    error = response.get("error")
    if isinstance(error, str) and error:
        raise InstrumentationFailed(error)
    resp_body = response.get("body")
    if not isinstance(resp_body, Mapping):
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
            # Malformed explicit field fails closed: confirm nothing.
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
    elif isinstance(raw_texts, (list, tuple)):
        parsed_texts: dict[str, str] = {}
        for item in raw_texts:
            if (
                not isinstance(item, (list, tuple))
                or len(item) != 2
                or not isinstance(item[0], str)
                or not item[0]
                or not isinstance(item[1], str)
                or not item[1]
            ):
                parsed_texts = {}
                break
            parsed_texts[item[0]] = item[1]
        if parsed_texts:
            delivery_texts = parsed_texts
    return _WireReceipt(
        seq=int(response.get("seq") or 0),
        body=dict(resp_body),
        delivery_ids=tuple(
            item for item in (delivery_ids or ()) if isinstance(item, str)
        ),
        valid=True,
        written_delivery_ids=written_delivery_ids,
        delivery_texts=delivery_texts,
    )


def _inst_exc_types() -> tuple[type[BaseException], ...]:
    native_mod = sys.modules.get("src.harness.native_session")
    if native_mod is not None:
        return (InstrumentationFailed, native_mod.InstrumentationFailed)
    return (InstrumentationFailed,)


def _write(stdout: TextIO, output: Mapping[str, object]) -> str:
    """Write one JSON document and flush it exactly once.

    A broken pipe is never retried and never replaced with a fallback
    document: the host parses one JSON object, so writing again after a
    partial failure would turn the first decision into a parse error.  The
    returned text is exactly what reached the stream, so an acknowledgement
    can only ever describe a complete write.
    """

    text = json.dumps(dict(output), ensure_ascii=False) + "\n"
    written = stdout.write(text)
    if isinstance(written, int) and written != len(text):
        raise BrokenPipeError("short write")
    stdout.flush()
    return text


def _native_actor(data: Mapping[str, object]) -> str | None:
    """Return the native sub-agent id only when it is a proven identity.

    Codex 0.160.0 declares an optional ``agent_id`` string on the hook input.
    A non-blank value is the host's own statement of which agent produced the
    event, so it may route a frame that would otherwise be ambiguous.  A
    blank, non-string or absent value proves nothing and stays absent; tool
    input and model text are never identities.
    """

    value = data.get("agent_id")
    if isinstance(value, str) and value.strip():
        return value
    return None


def _written_ack(
    session_id: str,
    actor: str | None,
    delivery_id: str,
    evidence_id: str,
) -> dict[str, object]:
    """Build the internal ``written`` confirmation for one delivery.

    The identifiers are deterministic so a replay of the same native event
    produces the same envelope and the runner's transaction dedups it instead
    of confirming twice.  When the native ``agent_id`` proved the actor it is
    carried verbatim, so the runner commits the confirmation to that same
    actor and never to a sibling on the shared session; without one the
    envelope keeps its old actor-free shape and only a single candidate can
    match.  The stage is exactly ``written``: nothing here may claim
    ``host_applied``/``model_visible`` or a successful intervention.
    """

    prefix = f"codex-ack:{session_id}"
    if actor is not None:
        prefix = f"{prefix}:{actor}"
    ack: dict[str, object] = {
        "event_id": f"{prefix}:{delivery_id}:written",
        "kind": "ack",
        "session_id": session_id,
        "delivery_id": delivery_id,
        "stage": "written",
        "evidence_id": evidence_id,
    }
    if actor is not None:
        ack["actor"] = actor
    return ack


def _written_deny(text: str) -> bool:
    """Return True only when *text* is a complete PreToolUse deny.

    ``handle_bound`` attaches the delivery ids of every decision to the outer
    receipt, but a Stop or a non-deny PreToolUse still writes ``{}`` (or
    guidance).  Those bytes never carried a decision the host can apply, so a
    delivery id alone is not proof of a write.  The confirmation is read back
    from the exact text that reached the stream: ``hookSpecificOutput`` must
    name ``PreToolUse``, set ``permissionDecision`` to ``deny`` and carry the
    non-blank reason that a deny always has.  Every other shape -- no output,
    a neutral ``{}``, guidance, or an error response -- is not a write.
    """

    try:
        output = json.loads(text)
    except (json.JSONDecodeError, ValueError):
        return False
    if not isinstance(output, Mapping):
        return False
    specific = output.get("hookSpecificOutput")
    if not isinstance(specific, Mapping):
        return False
    if specific.get("hookEventName") != "PreToolUse":
        return False
    if specific.get("permissionDecision") != "deny":
        return False
    reason = specific.get("permissionDecisionReason")
    return isinstance(reason, str) and bool(reason.strip())


def _component_has_full_disjoint_cover(
    comp_options: list[tuple[frozenset[tuple[str, str | int]], ...]],
    *,
    max_steps: int = 10_000,
) -> bool:
    """Return True iff a connected component admits a full disjoint cover.

    Every candidate in the component must take one option from its own
    option list such that all chosen options are pairwise disjoint.  Options
    are explored with an MRV ordering (fewest options first) so the search is
    deterministic and small; exceeding *max_steps* aborts and fails closed.
    """

    ordered = sorted(comp_options, key=len)
    steps = 0

    def _search(
        position: int, used: frozenset[tuple[str, str | int]]
    ) -> bool:
        nonlocal steps
        if steps > max_steps:
            return False
        if position == len(ordered):
            return True
        steps += 1
        for option in ordered[position]:
            if option & used:
                continue
            if _search(position + 1, used | option):
                return True
        return False

    return _search(0, frozenset())


def _delivery_text_lookup(
    delivery_texts: object,
) -> dict[str, str]:
    """Normalise a wire mapping or persisted ``(delivery_id, text)`` pairs."""

    if isinstance(delivery_texts, Mapping):
        return {
            key: value
            for key, value in delivery_texts.items()
            if isinstance(key, str) and key and isinstance(value, str)
        }
    lookup: dict[str, str] = {}
    if isinstance(delivery_texts, (tuple, list)):
        for item in delivery_texts:
            if (
                isinstance(item, (tuple, list))
                and len(item) == 2
                and isinstance(item[0], str)
                and item[0]
                and isinstance(item[1], str)
            ):
                lookup[item[0]] = item[1]
    return lookup


def _written_deliveries_to_confirm(
    text: str,
    delivery_ids: tuple[str, ...],
    *,
    written_delivery_ids: tuple[str, ...] | None = None,
    delivery_texts: (
        Mapping[str, str]
        | tuple[tuple[str, str], ...]
        | list[tuple[str, str]]
        | None
    ) = None,
) -> tuple[tuple[str, str], ...]:
    """Bind each delivery id to the exact text proven written to stdout.

    Only actionable output surfaces count as a write: a PreToolUse deny
    reason, a non-blank ``additionalContext`` on a guidance event, or a Stop
    ``decision == "block"`` reason.  A delivery id on the receipt is never
    proof on its own; the confirmation is read back from the exact bytes that
    reached the stream, and an ambiguous or partial write fails closed.

    ``written_delivery_ids is None`` means the wire omitted the field;
    an explicit empty tuple means zero deliveries were written and confirms
    nothing.  Matches are always exact and consume each written surface or
    paragraph at most once; substring and ``"\\n\\n"`` splitting forgeries
    never confirm.
    """

    try:
        output = json.loads(text)
    except (json.JSONDecodeError, ValueError):
        return ()
    if not isinstance(output, Mapping) or not output:
        return ()

    valid_ids: list[str] = []
    seen: set[str] = set()
    for delivery_id in delivery_ids:
        if (
            isinstance(delivery_id, str)
            and delivery_id
            and delivery_id not in seen
        ):
            seen.add(delivery_id)
            valid_ids.append(delivery_id)
    if not valid_ids:
        return ()
    if written_delivery_ids is not None and len(written_delivery_ids) == 0:
        return ()

    deny_reason: str | None = None
    additional_context: str | None = None
    specific = output.get("hookSpecificOutput")
    if isinstance(specific, Mapping):
        event_name = specific.get("hookEventName")
        if (
            event_name == "PreToolUse"
            and specific.get("permissionDecision") == "deny"
        ):
            reason = specific.get("permissionDecisionReason")
            if isinstance(reason, str) and reason.strip():
                deny_reason = reason.strip()
        if isinstance(event_name, str) and event_name in {
            "PreToolUse",
            "PostToolUse",
            "UserPromptSubmit",
            "PostToolUseFailure",
        }:
            context = specific.get("additionalContext")
            if isinstance(context, str) and context.strip():
                additional_context = context.strip()
    stop_reason: str | None = None
    if output.get("decision") == "block":
        reason = output.get("reason")
        if isinstance(reason, str) and reason.strip():
            stop_reason = reason.strip()

    written_surfaces = [
        surface
        for surface in (deny_reason, additional_context, stop_reason)
        if surface is not None
    ]
    if not written_surfaces:
        return ()

    # Rule A: explicit per-delivery text mapping; confirm only exact matches
    # against a whole surface or contiguous "\n\n"-delimited paragraphs of
    # additionalContext or a Stop reason.  Assignment is an order-independent
    # disjoint cover per conflict component, so competing candidates fail
    # closed together.
    if delivery_texts is not None:
        text_lookup = _delivery_text_lookup(delivery_texts)
        explicit_written: set[str] | None = None
        if written_delivery_ids is not None:
            explicit_written = set(written_delivery_ids)
        candidates: list[tuple[str, str]] = []
        for delivery_id in valid_ids:
            if (
                explicit_written is not None
                and delivery_id not in explicit_written
            ):
                continue
            expected = text_lookup.get(delivery_id)
            if not isinstance(expected, str):
                continue
            expected_text = expected.strip()
            if not expected_text:
                continue
            candidates.append((delivery_id, expected_text))
        if not candidates:
            return ()

        paragraphs: list[str] = []
        if additional_context is not None:
            paragraphs = [
                paragraph.strip()
                for paragraph in additional_context.split("\n\n")
                if paragraph.strip()
            ]
        stop_paragraphs: list[str] = []
        if stop_reason is not None:
            stop_paragraphs = [
                paragraph.strip()
                for paragraph in stop_reason.split("\n\n")
                if paragraph.strip()
            ]

        options: list[list[frozenset[tuple[str, str | int]]]] = []
        for _delivery_id, expected_text in candidates:
            candidate_options: list[frozenset[tuple[str, str | int]]] = []
            if deny_reason is not None and expected_text == deny_reason:
                candidate_options.append(frozenset({("surface", "deny")}))
            if additional_context is not None:
                for start in range(len(paragraphs)):
                    for end in range(start, len(paragraphs)):
                        if (
                            "\n\n".join(paragraphs[start : end + 1])
                            == expected_text
                        ):
                            candidate_options.append(
                                frozenset(
                                    ("para", idx)
                                    for idx in range(start, end + 1)
                                )
                            )
                if paragraphs and expected_text == additional_context:
                    candidate_options.append(
                        frozenset(
                            ("para", idx) for idx in range(len(paragraphs))
                        )
                    )
            if stop_reason is not None:
                for start in range(len(stop_paragraphs)):
                    for end in range(start, len(stop_paragraphs)):
                        if (
                            "\n\n".join(stop_paragraphs[start : end + 1])
                            == expected_text
                        ):
                            candidate_options.append(
                                frozenset(
                                    ("stop_para", idx)
                                    for idx in range(start, end + 1)
                                )
                            )
                if stop_paragraphs and expected_text == stop_reason:
                    candidate_options.append(
                        frozenset(
                            ("stop_para", idx)
                            for idx in range(len(stop_paragraphs))
                        )
                    )
            deduped: list[frozenset[tuple[str, str | int]]] = []
            for option in candidate_options:
                if option not in deduped:
                    deduped.append(option)
            options.append(deduped)

        matching_indices = [
            index for index, opts in enumerate(options) if opts
        ]
        if not matching_indices:
            return ()

        claimed_tokens: dict[int, frozenset[tuple[str, str | int]]] = {}
        for index in matching_indices:
            claimed: frozenset[tuple[str, str | int]] = frozenset()
            for option in options[index]:
                claimed = claimed | option
            claimed_tokens[index] = claimed

        adjacency: dict[int, set[int]] = {
            index: set() for index in matching_indices
        }
        for position, index in enumerate(matching_indices):
            for other in matching_indices[position + 1 :]:
                if claimed_tokens[index] & claimed_tokens[other]:
                    adjacency[index].add(other)
                    adjacency[other].add(index)

        confirmed_ids: set[str] = set()
        visited: set[int] = set()
        for seed in matching_indices:
            if seed in visited:
                continue
            component: list[int] = []
            frontier = [seed]
            visited.add(seed)
            while frontier:
                current = frontier.pop()
                component.append(current)
                for neighbour in adjacency[current]:
                    if neighbour not in visited:
                        visited.add(neighbour)
                        frontier.append(neighbour)
            comp_options: list[
                tuple[frozenset[tuple[str, str | int]], ...]
            ] = [tuple(options[index]) for index in component]
            if _component_has_full_disjoint_cover(comp_options):
                for index in component:
                    confirmed_ids.add(candidates[index][0])
        return tuple(
            (delivery_id, expected_text)
            for delivery_id, expected_text in candidates
            if delivery_id in confirmed_ids
        )

    # Rule B: explicit written ids without texts; bind only a single candidate
    # to a single unambiguous written surface.  Multiple candidates cannot be
    # proven apart without delivery_texts, so they fail closed.
    if written_delivery_ids is not None:
        explicit_set = set(written_delivery_ids)
        explicit_ids = tuple(
            delivery_id
            for delivery_id in valid_ids
            if delivery_id in explicit_set
        )
        if len(explicit_ids) != 1 or len(written_surfaces) != 1:
            return ()
        return ((explicit_ids[0], written_surfaces[0]),)

    # Rule C: default wire format; only a single candidate binds to the
    # primary written surface.  Multiple candidates sharing one stdout
    # document are never split on "\n\n" and fail closed.
    if len(valid_ids) == 1:
        return ((valid_ids[0], written_surfaces[0]),)
    return ()


def _confirm_written(
    state_dir: Path,
    session_id: str,
    actor: str | None,
    delivery_ids: tuple[str, ...],
    text: str,
    *,
    confirmed_items: tuple[tuple[str, str], ...] | None = None,
) -> None:
    """Send one independent ``written`` envelope per confirmed delivery.

    This runs only after ``_write`` completed and flushed an actionable
    output.  *actor* is the same proven native identity that routed the
    event, so the confirmation reaches exactly that agent.  Each candidate's
    evidence hashes its own bound text fragment when supplied.  A lost event
    or a failed confirmation stops the loop without touching stdout again, so
    a partial stream is never followed by a second object.
    """

    if confirmed_items is None:
        items = tuple(
            (delivery_id, text)
            for delivery_id in delivery_ids
            if isinstance(delivery_id, str) and delivery_id
        )
    else:
        items = tuple(
            (delivery_id, bound_text)
            for delivery_id, bound_text in confirmed_items
            if isinstance(delivery_id, str) and delivery_id
        )
    for delivery_id, bound_text in items:
        digest = hashlib.sha256(
            bound_text.encode("utf-8", "surrogatepass")
        ).hexdigest()[:32]
        evidence_id = f"codex-out:{digest}:{delivery_id}"
        try:
            submit(
                state_dir,
                "codex",
                _written_ack(session_id, actor, delivery_id, evidence_id),
                timeout_ms=5000,
            )
        except _inst_exc_types():
            break


def _runner_event(data: Mapping[str, object]) -> dict[str, object]:
    """Wrap one native payload as a deterministic C32 wire event.

    ``session_id`` and the optional ``agent_id`` are the routing facts the
    Codex 0.160 hook input states directly.  A non-blank native value is
    copied to the frame's top level where ``NativeRun`` narrows its binding
    candidates, so two actors on one session stay distinguishable.  Actor is
    never inferred from tool arguments or model text; a blank or non-string
    value stays absent and the old trust boundary applies.  The event id
    includes the proven actor, so identical call ids in sibling agents are
    separate idempotency keys while a replay of one actor still dedups.
    """

    session = str(data.get("session_id") or "")
    actor = _native_actor(data)
    name = str(data.get("hook_event_name") or "")
    scope = f"{session}:{actor}" if actor is not None else session
    digest = hashlib.sha256(
        json.dumps(
            data, sort_keys=True, ensure_ascii=False, default=str
        ).encode("utf-8")
    ).hexdigest()
    raw_tool_use_id = data.get("tool_use_id")
    if isinstance(raw_tool_use_id, str) and raw_tool_use_id.strip():
        call = raw_tool_use_id
    else:
        turn_id = str(data.get("turn_id") or "")
        call = f"{turn_id}:{digest[:16]}" if turn_id else digest[:16]
    event_id = f"codex:{scope}:{name}:{call}"
    event: dict[str, object] = {
        "event_id": event_id,
        "digest": digest,
        "epoch": 0,
        "payload": dict(data),
    }
    native_session = data.get("session_id")
    if isinstance(native_session, str) and native_session.strip():
        event["session_id"] = native_session
    if actor is not None:
        event["actor"] = actor
    return event


def _resolve_bridge_timeout_ms(default_ms: int = 5000) -> int:
    raw = os.environ.get("RQ4_BRIDGE_TIMEOUT_MS", "").strip()
    if raw.isdigit():
        parsed = int(raw)
        if parsed > 0:
            return parsed
    return default_ms


def run_codex_hook(
    stdin: TextIO,
    stdout: TextIO,
    *,
    state_dir: str | Path | None = None,
    ablation_arm: str | None = None,
) -> int:
    """Read one hook payload, govern it, and write the native output.

    Empty input, malformed JSON and non-object JSON are fail-open: ``{}`` is
    written and the process exits ``0``.  A valid payload is submitted to the
    C32 runner when ``state_dir`` names a live run; otherwise the host's own
    native permission stands and a neutral ``{}`` is written.
    """

    raw = stdin.read()
    if not raw.strip():
        _write(stdout, {})
        return 0
    try:
        data = json.loads(raw)
    except (json.JSONDecodeError, ValueError):
        _write(stdout, {})
        return 0
    if not isinstance(data, Mapping):
        _write(stdout, {})
        return 0

    if state_dir is not None:
        try:
            receipt = submit(
                Path(state_dir),
                "codex",
                _runner_event(data),
                timeout_ms=_resolve_bridge_timeout_ms(5000),
            )
        except _inst_exc_types():
            _write(stdout, {})
            return 0
        try:
            text = _write(stdout, receipt.body)
        except (BrokenPipeError, OSError):
            # No complete object reached the host, so no confirmation may be
            # sent and no second write is attempted.
            return 0
        session_id = data.get("session_id")
        if (
            receipt.delivery_ids
            and isinstance(session_id, str)
            and session_id.strip()
        ):
            raw_written_ids = getattr(
                receipt, "written_delivery_ids", None
            )
            if raw_written_ids is None:
                written_delivery_ids = None
            elif isinstance(raw_written_ids, (tuple, list)) and all(
                isinstance(item, str) and item for item in raw_written_ids
            ):
                written_delivery_ids = tuple(raw_written_ids)
            else:
                written_delivery_ids = ()
            raw_texts = getattr(receipt, "delivery_texts", None)
            delivery_texts = (
                raw_texts
                if isinstance(raw_texts, (Mapping, tuple, list))
                else None
            )
            confirmed = _written_deliveries_to_confirm(
                text,
                receipt.delivery_ids,
                written_delivery_ids=written_delivery_ids,
                delivery_texts=delivery_texts,
            )
            if confirmed:
                _confirm_written(
                    Path(state_dir),
                    session_id,
                    _native_actor(data),
                    receipt.delivery_ids,
                    text,
                    confirmed_items=confirmed,
                )
        return 0

    from src.engine.agent_adapters.codex import (  # noqa: PLC0415 - lazy import
        CodexOnlineHookBridge,
    )

    try:
        bridge = CodexOnlineHookBridge(ablation_arm=ablation_arm)
        output = bridge.handle_native_payload(data)
    except (TypeError, ValueError):
        output = {}
    _write(stdout, output)
    return 0


def main() -> int:
    """Process one hook payload from the real stdin/stdout."""

    return run_codex_hook(
        sys.stdin,
        sys.stdout,
        state_dir=os.environ.get("RQ4_STATE_DIR") or None,
        ablation_arm=os.environ.get("RQ4_ABLATION_ARM") or None,
    )


if __name__ == "__main__":
    raise SystemExit(main())
