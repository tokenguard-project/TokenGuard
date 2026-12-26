"""Standalone pure-stdlib hook client for TokenGuard user-plugin hosts.

Executed directly as::

    py -3.13 -S -I -X utf8 src/harness/user_plugin/hook_client.py \\
        --host claude|codex --state-dir <abs_dir>

Under ``-S -I`` the script directory, repo root and site-packages are absent
from ``sys.path``, so this module imports only the Python standard library and
never imports ``src.*``.  It always writes exactly one valid UTF-8 JSON object
to stdout and exits ``0``: every failure path fails open with ``{}``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import struct
import sys
import threading
import time
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DEFAULT_HOOK_TIMEOUT_MS = 7000
MAX_FRAME_BYTES = 8 * 1024 * 1024
FAIL_OPEN_LOG_FILENAME = "fail_open.log"
FAIL_OPEN_LOG_MAX_BYTES = 2 * 1024 * 1024
FAIL_OPEN_LOG_BACKUPS = 2
CONFIG_FILENAME = "plugin_config.json"
SOCKET_FILENAME = "native_session.sock"
_POSIX_MAX_SOCKET_BYTES = 96
MIN_ACK_BUDGET_S = 0.05
WIN_PROBE_MAX_MS = 150
ERROR_FILE_NOT_FOUND = 2
ERROR_PATH_NOT_FOUND = 3
ERROR_SEM_TIMEOUT = 121
ERROR_PIPE_BUSY = 231

_SAFE_REASON = re.compile(r"[A-Za-z0-9_:-]{1,64}")
_STDOUT_WRITTEN = False
_KERNEL32: Any = None


def _elapsed_ms(t0: float) -> float:
    return (time.monotonic() - t0) * 1000.0


def _write_stdout_bytes(data: bytes) -> bool:
    global _STDOUT_WRITTEN
    try:
        buffer = sys.stdout.buffer
        buffer.write(data)
        buffer.flush()
    except Exception:  # noqa: BLE001 - host closed the stream
        return False
    _STDOUT_WRITTEN = True
    return True


def _write_empty() -> bool:
    return _write_stdout_bytes(b"{}\n")


def _rotate_fail_open_if_oversized(
    target: Path,
    max_bytes: int = FAIL_OPEN_LOG_MAX_BYTES,
    backups: int = FAIL_OPEN_LOG_BACKUPS,
) -> None:
    try:
        if not target.is_file() or target.stat().st_size < max_bytes:
            return
        for idx in range(backups, 0, -1):
            dst = target.with_name(f"{target.name}.{idx}")
            src = target if idx == 1 else target.with_name(f"{target.name}.{idx - 1}")
            if src.exists():
                os.replace(src, dst)
                if os.name != "nt":
                    os.chmod(dst, 0o600)
    except OSError:
        return


def _record_fail_open(
    state_dir: Path,
    *,
    host: str,
    reason: str,
    latency_ms: float | None = None,
) -> None:
    record = {
        "ts": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "host": str(host),
        "reason": str(reason),
        "latency_ms": (
            round(float(latency_ms), 1) if latency_ms is not None else None
        ),
    }
    try:
        target = Path(state_dir) / FAIL_OPEN_LOG_FILENAME
        target.parent.mkdir(parents=True, exist_ok=True)
        _rotate_fail_open_if_oversized(
            target, FAIL_OPEN_LOG_MAX_BYTES, FAIL_OPEN_LOG_BACKUPS
        )
        line = json.dumps(record, ensure_ascii=False) + "\n"
        if os.name != "nt":
            fd = os.open(
                str(target),
                os.O_WRONLY | os.O_CREAT | os.O_APPEND,
                0o600,
            )
            try:
                handle = os.fdopen(fd, "a", encoding="utf-8", newline="\n")
            except BaseException:
                os.close(fd)
                raise
            with handle:
                handle.write(line)
            try:
                os.chmod(target, 0o600)
            except OSError:
                pass
        else:
            with open(target, "a", encoding="utf-8", newline="\n") as handle:
                handle.write(line)
    except Exception:  # noqa: BLE001 - best-effort diagnostic
        return


def _dedupe_ids(value: Any) -> tuple[str, ...]:
    if not isinstance(value, (list, tuple)):
        return ()
    seen: set[str] = set()
    result: list[str] = []
    for item in value:
        if isinstance(item, str) and item and item not in seen:
            seen.add(item)
            result.append(item)
    return tuple(result)


def _iter_strings(value: Any) -> list[str]:
    strings: list[str] = []
    stack: list[Any] = [value]
    while stack:
        current = stack.pop()
        if isinstance(current, str):
            strings.append(current)
        elif isinstance(current, Mapping):
            stack.extend(current.values())
        elif isinstance(current, (list, tuple)):
            stack.extend(current)
    return strings


def _extract_codex_written_surfaces(
    output: Mapping[str, Any],
) -> tuple[str | None, str | None, str | None]:
    deny_reason: str | None = None
    additional_context: str | None = None
    stop_reason: str | None = None
    specific = output.get("hookSpecificOutput")
    if isinstance(specific, Mapping):
        ev = specific.get("hookEventName")
        if ev == "PreToolUse" and specific.get("permissionDecision") == "deny":
            reason = specific.get("permissionDecisionReason")
            if isinstance(reason, str) and reason.strip():
                deny_reason = reason.strip()
        if isinstance(ev, str) and ev in {
            "PreToolUse",
            "PostToolUse",
            "UserPromptSubmit",
            "PostToolUseFailure",
        }:
            ctx = specific.get("additionalContext")
            if isinstance(ctx, str) and ctx.strip():
                additional_context = ctx.strip()
    if output.get("decision") == "block":
        reason = output.get("reason")
        if isinstance(reason, str) and reason.strip():
            stop_reason = reason.strip()
    return deny_reason, additional_context, stop_reason


def _text_matches_codex_surfaces(
    expected_text: str,
    deny_reason: str | None,
    additional_context: str | None,
    stop_reason: str | None,
) -> bool:
    expected = expected_text.strip()
    if not expected:
        return False
    if deny_reason is not None and expected == deny_reason:
        return True
    for surface in (additional_context, stop_reason):
        if surface is None:
            continue
        if expected == surface:
            return True
        paragraphs = [
            paragraph.strip()
            for paragraph in surface.split("\n\n")
            if paragraph.strip()
        ]
        for start in range(len(paragraphs)):
            for end in range(start, len(paragraphs)):
                if "\n\n".join(paragraphs[start : end + 1]) == expected:
                    return True
    return False


def _resolve_ack_ids(
    host: str,
    delivery_ids: tuple[str, ...],
    written_delivery_ids: tuple[str, ...] | None,
    delivery_texts: dict[str, str] | None,
    written_stdout_text: str,
) -> tuple[str, ...]:
    try:
        parsed = json.loads(written_stdout_text)
    except (ValueError, TypeError):
        return ()
    if not isinstance(parsed, dict) or not parsed:
        return ()

    valid_ids = _dedupe_ids(delivery_ids)
    if not valid_ids:
        return ()

    host_norm = (host or "").strip().lower()
    if written_delivery_ids is not None:
        if len(written_delivery_ids) == 0:
            return ()
        allowed = set(written_delivery_ids)
        candidates = tuple(d for d in valid_ids if d in allowed)
        if not candidates:
            return ()
    else:
        candidates = tuple(valid_ids)

    if host_norm in ("claude", "claude_code"):
        if delivery_texts is not None:
            if not delivery_texts:
                return ()
            strings = _iter_strings(parsed)
            matched: list[str] = []
            for delivery_id in candidates:
                text = delivery_texts.get(delivery_id)
                if not isinstance(text, str) or not text.strip():
                    continue
                needle = text.strip()
                if any(needle in item for item in strings):
                    matched.append(delivery_id)
            return tuple(matched)
        return candidates

    if host_norm == "codex":
        deny_reason, additional_context, stop_reason = (
            _extract_codex_written_surfaces(parsed)
        )
        if (
            deny_reason is None
            and additional_context is None
            and stop_reason is None
        ):
            return ()
        if delivery_texts is not None:
            if not delivery_texts:
                return ()
            matched = []
            for delivery_id in candidates:
                text = delivery_texts.get(delivery_id)
                if not isinstance(text, str) or not text:
                    continue
                if _text_matches_codex_surfaces(
                    text, deny_reason, additional_context, stop_reason
                ):
                    matched.append(delivery_id)
            return tuple(matched)
        return candidates

    return ()


def _send_frame(conn: Any, payload: Mapping[str, Any]) -> None:
    body = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    ).encode("utf-8")
    if len(body) > MAX_FRAME_BYTES:
        raise ValueError("frame_too_large")
    conn.send_bytes(struct.pack(">I", len(body)) + body)


def _recv_frame(conn: Any) -> dict[str, Any]:
    frame = conn.recv_bytes()
    if len(frame) < 4:
        raise ValueError("short_frame")
    length = struct.unpack(">I", frame[:4])[0]
    if length != len(frame) - 4 or length > MAX_FRAME_BYTES:
        raise ValueError("bad_frame")
    decoded = json.loads(frame[4:].decode("utf-8"))
    if not isinstance(decoded, dict):
        raise ValueError("not_an_object")
    return decoded


def _classify_ipc_error(exc: Exception) -> str:
    if isinstance(exc, ValueError):
        return "wire_error"
    if isinstance(exc, TimeoutError):
        return "timeout"
    if isinstance(exc, FileNotFoundError):
        return "daemon_offline"
    winerror = getattr(exc, "winerror", None)
    if winerror in (ERROR_FILE_NOT_FOUND, ERROR_PATH_NOT_FOUND):
        return "daemon_offline"
    if winerror in (ERROR_SEM_TIMEOUT, ERROR_PIPE_BUSY):
        return "pipe_busy"
    return "ipc_error"


def _probe_pipe(address: str, deadline: float) -> str | None:
    if os.name == "nt":
        global _KERNEL32
        try:
            import ctypes

            if _KERNEL32 is None:
                kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
                kernel32.WaitNamedPipeW.argtypes = (
                    ctypes.c_wchar_p,
                    ctypes.c_uint32,
                )
                kernel32.WaitNamedPipeW.restype = ctypes.c_int
                _KERNEL32 = kernel32
            probe_ms = max(
                1,
                min(
                    WIN_PROBE_MAX_MS,
                    int(
                        max(0.001, deadline - time.monotonic()) * 1000
                    ),
                ),
            )
            ok = _KERNEL32.WaitNamedPipeW(address, probe_ms)
        except Exception:  # noqa: BLE001 - treat probe failure as offline
            return "pipe_error_0"
        if ok == 0:
            err = ctypes.get_last_error()
            if err in (ERROR_FILE_NOT_FOUND, ERROR_PATH_NOT_FOUND):
                return "daemon_offline"
            if err in (ERROR_SEM_TIMEOUT, ERROR_PIPE_BUSY):
                return "pipe_busy"
            return f"pipe_error_{err}"
        return None
    if not os.path.exists(address):
        return "daemon_offline"
    return None


def _ipc_worker(
    address: str,
    family: str,
    request: Mapping[str, Any],
    deadline: float,
    holder: dict[str, Any],
) -> None:
    try:
        from multiprocessing.connection import Client

        if deadline - time.monotonic() <= 0:
            holder["reason"] = "timeout"
            return
        conn = Client(address, family=family)
        try:
            _send_frame(conn, request)
            remaining = deadline - time.monotonic()
            if remaining <= 0 or not conn.poll(remaining):
                holder["reason"] = "timeout"
                return
            holder["response"] = _recv_frame(conn)
        finally:
            try:
                conn.close()
            except Exception:  # noqa: BLE001 - close is best effort
                pass
    except Exception as exc:  # noqa: BLE001 - every IPC fault is neutral
        holder["reason"] = _classify_ipc_error(exc)


def _bounded_ipc(
    address: str,
    family: str,
    request: Mapping[str, Any],
    deadline: float,
) -> tuple[dict[str, Any], bool]:
    holder: dict[str, Any] = {}
    thread = threading.Thread(
        target=_ipc_worker,
        args=(address, family, request, deadline, holder),
        daemon=True,
    )
    thread.start()
    thread.join(timeout=max(0.01, deadline - time.monotonic()))
    return holder, thread.is_alive()


def _send_ack(
    address: str,
    family: str,
    request: Mapping[str, Any],
    deadline: float,
) -> bool:
    if deadline - time.monotonic() <= MIN_ACK_BUDGET_S:
        return False
    if _probe_pipe(address, deadline) is not None:
        return False
    holder, alive = _bounded_ipc(address, family, request, deadline)
    if alive:
        os._exit(0)
    return holder.get("response") is not None and holder.get("reason") is None


def _parse_args(argv: list[str] | None) -> argparse.Namespace | None:
    parser = argparse.ArgumentParser(add_help=False, exit_on_error=False)
    parser.add_argument("--host", choices=("claude", "codex"))
    parser.add_argument("--state-dir", default=None)
    parser.add_argument("--config", default=None)
    parser.add_argument("--timeout-ms", type=int, default=None)
    try:
        args, _unknown = parser.parse_known_args(argv)
    except (argparse.ArgumentError, SystemExit):
        return None
    if args.host not in ("claude", "codex"):
        return None
    return args


def main(argv: list[str] | None = None) -> int:
    t0 = time.monotonic()

    # Step 0: immediate RQ4 guard, before any argument parsing or I/O.
    if os.environ.get("RQ4_RUN_ID", "").strip():
        _write_empty()
        return 0

    args = _parse_args(argv)
    if args is None:
        _write_empty()
        return 0
    host = args.host

    has_explicit_state_dir = bool(args.state_dir)
    if has_explicit_state_dir:
        state_dir = Path(args.state_dir).expanduser().resolve(strict=False)
    elif args.config:
        state_dir = (
            Path(args.config).expanduser().resolve(strict=False).parent
        )
    else:
        state_dir = Path.home().joinpath(".tokenguard").resolve(strict=False)
    cfg_path = (
        Path(args.config).expanduser()
        if args.config
        else state_dir / CONFIG_FILENAME
    )

    # Step 1: binary UTF-8 stdin read.
    raw_bytes = sys.stdin.buffer.read()
    raw_text = raw_bytes.decode("utf-8", errors="replace")
    if not raw_text.strip():
        _write_empty()
        return 0
    try:
        payload = json.loads(raw_text)
    except (ValueError, TypeError):
        _write_empty()
        return 0
    if not isinstance(payload, dict):
        _write_empty()
        return 0

    # Step 2: static config check.
    if not cfg_path.exists():
        if state_dir.is_dir():
            _record_fail_open(
                state_dir,
                host=host,
                reason="config_missing",
                latency_ms=_elapsed_ms(t0),
            )
        _write_empty()
        return 0
    try:
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError):
        if state_dir.is_dir():
            _record_fail_open(
                state_dir,
                host=host,
                reason="config_invalid",
                latency_ms=_elapsed_ms(t0),
            )
        _write_empty()
        return 0
    if not isinstance(cfg, dict):
        if state_dir.is_dir():
            _record_fail_open(
                state_dir,
                host=host,
                reason="config_invalid",
                latency_ms=_elapsed_ms(t0),
            )
        _write_empty()
        return 0

    if not has_explicit_state_dir:
        cfg_state_dir = cfg.get("state_dir")
        if isinstance(cfg_state_dir, str) and cfg_state_dir.strip():
            state_dir = (
                Path(cfg_state_dir).expanduser().resolve(strict=False)
            )

    if cfg.get("mode") == "off":
        _write_empty()
        return 0
    hosts_enabled = cfg.get("hosts_enabled")
    if (
        isinstance(hosts_enabled, (list, tuple))
        and host not in hosts_enabled
    ):
        _write_empty()
        return 0

    # Step 3: pipe address (exact match with config.py / native_session.py).
    if os.name == "nt":
        digest = hashlib.sha256(
            str(Path(state_dir).resolve()).encode("utf-8")
        ).hexdigest()[:24]
        address = rf"\\.\pipe\rq4-native-{digest}"
    else:
        resolved = Path(state_dir).resolve(strict=False)
        candidate = str(resolved / SOCKET_FILENAME)
        if len(candidate.encode("utf-8")) <= _POSIX_MAX_SOCKET_BYTES:
            address = candidate
        else:
            digest = hashlib.sha256(str(resolved).encode("utf-8")).hexdigest()[:24]
            address = f"/tmp/rq4-{digest}.sock"
    pipe_name = cfg.get("pipe_name")
    if isinstance(pipe_name, str) and pipe_name.strip():
        address = pipe_name.strip()

    # Step 4: end-to-end bounded deadline IPC.
    if args.timeout_ms is not None and args.timeout_ms > 0:
        timeout_ms = args.timeout_ms
    elif (
        isinstance(cfg.get("hook_timeout_ms"), int)
        and not isinstance(cfg.get("hook_timeout_ms"), bool)
        and cfg.get("hook_timeout_ms") > 0
    ):
        timeout_ms = cfg["hook_timeout_ms"]
    else:
        timeout_ms = DEFAULT_HOOK_TIMEOUT_MS
    deadline = time.monotonic() + timeout_ms / 1000.0
    family = "AF_PIPE" if os.name == "nt" else "AF_UNIX"

    probe_reason = _probe_pipe(address, deadline)
    if probe_reason is not None:
        _record_fail_open(
            state_dir,
            host=host,
            reason=probe_reason,
            latency_ms=_elapsed_ms(t0),
        )
        _write_empty()
        return 0

    # Step 5: host normalization.
    hook_event_name = str(payload.get("hook_event_name") or "")
    session_id = str(payload.get("session_id") or "")
    actor: str | None = None
    if host == "claude":
        canonical = json.dumps(
            payload, ensure_ascii=False, sort_keys=True, default=str
        )
        event_id = "claude:" + hashlib.sha256(
            canonical.encode("utf-8", "surrogatepass")
        ).hexdigest()[:32]
        event: dict[str, Any] = {
            "kind": "hook",
            "event_id": event_id,
            "session_id": session_id,
            "hook_event_name": hook_event_name,
            "payload": dict(payload),
        }
    else:
        actor = None
        for actor_key in ("agent_id", "subagent_id", "agent"):
            candidate = payload.get(actor_key)
            if isinstance(candidate, str) and candidate.strip():
                actor = candidate.strip()
                break
            if isinstance(candidate, Mapping):
                nested = (
                    candidate.get("id")
                    or candidate.get("agent_id")
                    or candidate.get("subagent_id")
                )
                if isinstance(nested, str) and nested.strip():
                    actor = nested.strip()
                    break
        digest = hashlib.sha256(
            json.dumps(
                payload, sort_keys=True, ensure_ascii=False, default=str
            ).encode("utf-8")
        ).hexdigest()
        raw_tool_use_id = payload.get("tool_use_id")
        raw_turn_id = payload.get("turn_id")
        if isinstance(raw_tool_use_id, str) and raw_tool_use_id.strip():
            call = raw_tool_use_id.strip()
        elif isinstance(raw_turn_id, str) and raw_turn_id.strip():
            call = f"{raw_turn_id.strip()}:{digest[:12]}"
        else:
            call = digest[:12]
        scope = f"{session_id}:{actor}" if actor is not None else session_id
        event_id = f"codex:{scope}:{hook_event_name}:{call}"
        event = {
            "event_id": event_id,
            "digest": digest,
            "epoch": 0,
            "hook_event_name": hook_event_name,
            "payload": dict(payload),
        }
        if session_id.strip():
            event["session_id"] = session_id
        if actor is not None:
            event["actor"] = actor

    request = {"host": host, "event": event}
    holder, alive = _bounded_ipc(address, family, request, deadline)
    if alive:
        _record_fail_open(
            state_dir,
            host=host,
            reason="timeout",
            latency_ms=_elapsed_ms(t0),
        )
        try:
            sys.stdout.buffer.write(b"{}\n")
            sys.stdout.buffer.flush()
        except Exception:  # noqa: BLE001 - exiting regardless
            pass
        os._exit(0)

    response = holder.get("response")
    if not isinstance(response, dict):
        reason = holder.get("reason")
        if not isinstance(reason, str) or not reason:
            reason = "daemon_offline"
        _record_fail_open(
            state_dir,
            host=host,
            reason=reason,
            latency_ms=_elapsed_ms(t0),
        )
        _write_empty()
        return 0

    error = response.get("error")
    if isinstance(error, str) and error:
        reason = error if _SAFE_REASON.fullmatch(error) else "daemon_error"
        _record_fail_open(
            state_dir,
            host=host,
            reason=reason,
            latency_ms=_elapsed_ms(t0),
        )
        _write_empty()
        return 0
    body = response.get("body")
    if not isinstance(body, dict):
        _record_fail_open(
            state_dir,
            host=host,
            reason="invalid_response",
            latency_ms=_elapsed_ms(t0),
        )
        _write_empty()
        return 0

    if host == "claude":
        if hook_event_name in {"Stop", "SubagentStop"}:
            output: dict[str, Any] = {}
        else:
            raw_out = body.get("output")
            if isinstance(raw_out, dict):
                output = dict(raw_out)
            else:
                _record_fail_open(
                    state_dir,
                    host=host,
                    reason="invalid_output",
                    latency_ms=_elapsed_ms(t0),
                )
                _write_empty()
                return 0
    else:
        output = dict(body)
        if (
            hook_event_name in {"Stop", "SubagentStop"}
            and output.get("decision") == "block"
        ):
            output = {}

    delivery_ids = _dedupe_ids(
        response.get("delivery_ids")
        if isinstance(response.get("delivery_ids"), (list, tuple))
        else ()
    )
    written_delivery_ids: tuple[str, ...] | None
    if "written_delivery_ids" not in response:
        written_delivery_ids = None
    else:
        raw_written = response.get("written_delivery_ids")
        if isinstance(raw_written, (list, tuple)) and all(
            isinstance(item, str) and item for item in raw_written
        ):
            written_delivery_ids = _dedupe_ids(raw_written)
        else:
            written_delivery_ids = ()
    raw_texts = response.get("delivery_texts")
    delivery_texts: dict[str, str] | None
    if "delivery_texts" not in response or raw_texts is None:
        delivery_texts = None
    elif isinstance(raw_texts, Mapping) and all(
        isinstance(key, str)
        and key
        and isinstance(value, str)
        and value
        for key, value in raw_texts.items()
    ):
        delivery_texts = dict(raw_texts)
    else:
        delivery_texts = {}

    stdout_text = json.dumps(output, ensure_ascii=False) + "\n"
    stdout_bytes = stdout_text.encode("utf-8")
    if not _write_stdout_bytes(stdout_bytes):
        return 0

    # Host ACK protocol: only after a complete stdout write with budget left.
    if deadline - time.monotonic() <= MIN_ACK_BUDGET_S:
        return 0
    ack_ids = _resolve_ack_ids(
        host,
        delivery_ids,
        written_delivery_ids,
        delivery_texts,
        stdout_text,
    )
    if not ack_ids:
        return 0

    if host == "claude":
        evidence_digest = hashlib.sha256(
            stdout_text.encode("utf-8", "surrogatepass")
        ).hexdigest()[:32]
        ack_event: dict[str, Any] = {
            "kind": "ack",
            "event_id": f"claude-ack:{event_id}:{evidence_digest[:12]}",
            "session_id": session_id,
            "delivery_ids": list(ack_ids),
            "written": True,
            "stage": "written",
            "evidence_id": f"claude-out:{evidence_digest}",
        }
        if len(ack_ids) == 1:
            ack_event["delivery_id"] = ack_ids[0]
        _send_ack(
            address,
            family,
            {"host": "claude", "event": ack_event},
            deadline,
        )
        return 0

    prefix = (
        f"codex-ack:{session_id}:{actor}"
        if actor is not None
        else f"codex-ack:{session_id}"
    )
    for delivery_id in ack_ids:
        if deadline - time.monotonic() <= MIN_ACK_BUDGET_S:
            break
        if delivery_texts:
            bound_text = delivery_texts.get(delivery_id, stdout_text)
        else:
            bound_text = stdout_text
        did_digest = hashlib.sha256(
            bound_text.encode("utf-8", "surrogatepass")
        ).hexdigest()[:32]
        ack_event = {
            "event_id": f"{prefix}:{delivery_id}:written",
            "kind": "ack",
            "session_id": session_id,
            "delivery_id": delivery_id,
            "delivery_ids": [delivery_id],
            "stage": "written",
            "evidence_id": f"codex-out:{did_digest}:{delivery_id}",
        }
        if actor is not None:
            ack_event["actor"] = actor
        if not _send_ack(
            address,
            family,
            {"host": "codex", "event": ack_event},
            deadline,
        ):
            break
    return 0


if __name__ == "__main__":
    try:
        _exit_code = main()
    except Exception:  # noqa: BLE001 - never emit a traceback to stderr
        if not _STDOUT_WRITTEN:
            try:
                _write_empty()
            except Exception:  # noqa: BLE001
                pass
        _exit_code = 0
    raise SystemExit(_exit_code)
