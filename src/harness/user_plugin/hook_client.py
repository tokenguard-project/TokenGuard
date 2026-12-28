"""Standalone pure-stdlib hook client for TokenGuard user-plugin hosts.

Executed directly as::

    py -3.13 -S -I -X utf8 src/harness/user_plugin/hook_client.py \\
        --host claude|codex|antigravity|cursor --state-dir <abs_dir>

Under ``-S -I`` the script directory, repo root and site-packages are absent
from ``sys.path``, so the script loads its sibling protocol by file path.
The client and protocol use only the standard library. The client writes a
UTF-8 JSON object to stdout and exits ``0`` on failure with ``{}``.
"""

from __future__ import annotations

import os
import sys
import time
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import argparse
    from collections.abc import Mapping
    from pathlib import Path
    from types import ModuleType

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

_SAFE_REASON = r"[A-Za-z0-9_:-]{1,64}"
_STDOUT_WRITTEN = False
_KERNEL32: Any = None


def _elapsed_ms(t0: float) -> float:
    return (time.monotonic() - t0) * 1000.0


def _write_stdout_bytes(data: bytes) -> bool:
    global _STDOUT_WRITTEN
    try:
        buffer = getattr(sys.stdout, "buffer", None)
        if buffer is None:
            text = data.decode("utf-8")
            written = sys.stdout.write(text) == len(text)
            sys.stdout.flush()
        else:
            written = buffer.write(data) == len(data)
            buffer.flush()
    except Exception:  # noqa: BLE001 - host closed the stream
        return False
    _STDOUT_WRITTEN = written
    return written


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
    import json
    from datetime import datetime, timezone
    from pathlib import Path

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


def _send_frame(conn: Any, payload: Mapping[str, Any]) -> None:
    import json
    import struct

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
    import json
    import struct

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
    import threading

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


def _is_internal_judge() -> bool:
    if __package__:
        from .judge_contracts import is_internal_judge_env

        return is_internal_judge_env(os.environ)

    # Isolated script execution has no package on sys.path.
    env = os.environ
    if env.get("TOKENGUARD_BYPASS", "").strip().lower() in {"1", "true", "yes", "on"}:
        return True
    if env.get("TOKENGUARD_ROLE") == "semantic_judge":
        return True
    try:
        return int(env.get("TOKENGUARD_JUDGE_DEPTH", "0")) >= 1
    except ValueError:
        return False


def _load_hook_protocol() -> ModuleType:
    if __package__:
        from . import hook_protocol

        return hook_protocol

    from importlib.util import module_from_spec, spec_from_file_location
    from pathlib import Path

    spec = spec_from_file_location("hook_protocol", Path(__file__).with_name("hook_protocol.py"))
    if spec is None or spec.loader is None:
        raise ImportError("hook_protocol")
    protocol = module_from_spec(spec)
    spec.loader.exec_module(protocol)
    return protocol


def _parse_args(argv: list[str] | None, hosts: tuple[str, ...]) -> argparse.Namespace | None:
    import argparse

    parser = argparse.ArgumentParser(add_help=False, exit_on_error=False)
    parser.add_argument("--host", choices=(*hosts, "agy"))
    parser.add_argument("--state-dir", default=None)
    parser.add_argument("--config", default=None)
    parser.add_argument("--timeout-ms", type=int, default=None)
    try:
        args, _unknown = parser.parse_known_args(argv)
    except (argparse.ArgumentError, SystemExit):
        return None
    if args.host is None:
        return None
    if args.host == "agy":
        args.host = "antigravity"
    return args


def _resolve_state_dir(args: argparse.Namespace) -> tuple[Path, Path, bool]:
    from pathlib import Path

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
    return state_dir, cfg_path, has_explicit_state_dir


def main(argv: list[str] | None = None) -> int:
    global _STDOUT_WRITTEN
    _STDOUT_WRITTEN = False
    if _is_internal_judge() or os.environ.get("RQ4_RUN_ID", "").strip():
        _write_empty()
        return 0

    t0 = time.monotonic()
    args: argparse.Namespace | None = None
    try:
        protocol = _load_hook_protocol()
        args = _parse_args(argv, protocol.HOOK_CLIENT_HOSTS)
        if args is None:
            _write_empty()
            return 0
        return _run_hook(args, protocol, t0)
    except Exception as exc:  # noqa: BLE001 - all hosts must fail open
        if args is not None:
            try:
                state_dir, _, _ = _resolve_state_dir(args)
                reason = f"unexpected_error:{type(exc).__name__}"[:64]
                _record_fail_open(
                    state_dir,
                    host=args.host,
                    reason=reason,
                    latency_ms=_elapsed_ms(t0),
                )
            except Exception:  # noqa: BLE001 - best-effort diagnostic
                pass
        if not _STDOUT_WRITTEN:
            _write_empty()
        return 0


def _run_hook(args: argparse.Namespace, protocol: ModuleType, t0: float) -> int:
    import hashlib
    import json
    import re
    from pathlib import Path

    host = args.host
    state_dir, cfg_path, has_explicit_state_dir = _resolve_state_dir(args)

    # Step 1: binary UTF-8 stdin read.
    raw_bytes = sys.stdin.buffer.read()
    try:
        raw_text = raw_bytes.decode("utf-8-sig")
    except UnicodeDecodeError:
        if state_dir.is_dir():
            _record_fail_open(
                state_dir, host=host, reason="invalid_stdin_encoding", latency_ms=_elapsed_ms(t0)
            )
        _write_empty()
        return 0
    if not raw_text.strip():
        _write_empty()
        return 0
    try:
        payload = json.loads(raw_text)
    except (ValueError, TypeError):
        payload = None
    if not isinstance(payload, dict):
        if state_dir.is_dir():
            _record_fail_open(
                state_dir, host=host, reason="invalid_stdin_json", latency_ms=_elapsed_ms(t0)
            )
        _write_empty()
        return 0
    if (
        host == "claude"
        and isinstance(payload.get("cursor_version"), str)
        and payload["cursor_version"].strip()
    ):
        # Cursor automatically loads ~/.claude/settings.json hooks; skip here so
        # Cursor events are governed solely by the Cursor hook registration.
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

    request = protocol.encode_wire_event(host, payload)
    event = request["event"]
    hook_event_name = event["hook_event_name"]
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
        reason = error if re.fullmatch(_SAFE_REASON, error) else "daemon_error"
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
        if hook_event_name not in {"Stop", "SubagentStop"} and not isinstance(
            body.get("output"), dict
        ):
            _record_fail_open(
                state_dir,
                host=host,
                reason="invalid_output",
                latency_ms=_elapsed_ms(t0),
            )
            _write_empty()
            return 0
    elif host != "codex" and body.keys() == {"output"}:
        body = body["output"]

    output = protocol.sanitize_host_stdout(host, hook_event_name, body)
    stdout_text = (
        json.dumps(output, ensure_ascii=False) + "\n"
        if output
        else protocol.neutral_stdout_for_host(host)
    )
    if not _write_stdout_bytes(stdout_text.encode("utf-8")):
        return 0

    # Receipt ACKs are only sent after stdout has been flushed.
    if deadline - time.monotonic() <= MIN_ACK_BUDGET_S:
        return 0
    receipt = {**response, "event": event}
    if host == "codex":
        for ack in protocol.iter_written_acks(host, receipt, output):
            if not _send_ack(address, family, ack, deadline):
                break
    else:
        ack = protocol.build_written_ack(host, receipt, output)
        if ack is not None:
            _send_ack(address, family, ack, deadline)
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
