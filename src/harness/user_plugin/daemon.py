"""Bounded-concurrency IPC daemon for the TokenGuard user plugin.

Wire framing matches ``hook_client.py`` and ``src/harness/native_session.py``:
a 4-byte big-endian uint32 length prefix followed by a UTF-8 JSON object.
Every accepted connection is handed to a bounded thread pool immediately so a
slow session can never block ``accept()`` for another session.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import signal
import socket
import struct
import threading
import time
from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from multiprocessing.connection import Client, Listener
from pathlib import Path
from typing import Any

from src.engine.detection.redundancy.online_runtime import SemanticRuntime
from src.harness.user_plugin.config import (
    PluginConfig,
    atomic_write_json,
    compute_pipe_address,
    daemon_info_path,
    effective_pipe_address,
    load_config,
)
from src.harness.user_plugin.observation import neutral_wire_envelope
from src.harness.user_plugin.savings import write_status_snapshot
from src.harness.user_plugin.sessions import SessionManager
from src.harness.user_plugin.telemetry import (
    TelemetryLogger,
    read_fail_open_summary,
)

MAX_FRAME_BYTES = 8 * 1024 * 1024
DEFAULT_EVICT_INTERVAL_S: float = 60.0
DEFAULT_IDLE_SCOPE_TTL_S: float = 1800.0
DEFAULT_AUDIT_TTL_S: float = 7.0 * 24.0 * 3600.0


def _prune_stale_files(
    root: Path,
    max_age_s: float,
    *,
    pattern: str = "*",
    now: float | None = None,
) -> int:
    if max_age_s < 0 or not root.is_dir():
        return 0
    current = time.time() if now is None else float(now)
    removed = 0
    try:
        entries = list(root.rglob(pattern))
    except OSError:
        return 0
    for path in entries:
        try:
            if not path.is_file() or path.is_symlink():
                continue
            if current - path.stat().st_mtime > max_age_s:
                path.unlink()
                removed += 1
        except OSError:
            continue
    return removed


def _is_pid_alive(pid: int) -> bool:
    if isinstance(pid, bool) or not isinstance(pid, int) or pid <= 0:
        return False
    if os.name == "nt":
        try:
            import ctypes

            process_query_limited_info = 0x1000
            still_active = 259
            handle = ctypes.windll.kernel32.OpenProcess(
                process_query_limited_info, False, pid
            )
            if not handle:
                return False
            try:
                exit_code = ctypes.c_ulong()
                if ctypes.windll.kernel32.GetExitCodeProcess(
                    handle, ctypes.byref(exit_code)
                ):
                    return exit_code.value == still_active
                return True
            finally:
                ctypes.windll.kernel32.CloseHandle(handle)
        except Exception:  # noqa: BLE001 - best effort on Windows
            return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


def _read_daemon_info(state_dir: Path | str) -> dict[str, Any] | None:
    info_path = daemon_info_path(state_dir)
    if not info_path.is_file():
        return None
    try:
        raw = json.loads(info_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return None
    return raw if isinstance(raw, dict) else None


def _is_posix_socket_active(socket_path: Path) -> bool:
    if os.name == "nt":
        return False
    if not socket_path.exists():
        return False
    af_unix = getattr(socket, "AF_UNIX", None)
    if af_unix is None:
        return False
    probe = socket.socket(af_unix, socket.SOCK_STREAM)
    try:
        probe.settimeout(0.2)
        probe.connect(str(socket_path))
        return True
    except OSError:
        return False
    finally:
        try:
            probe.close()
        except OSError:
            pass


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _family() -> str:
    return "AF_PIPE" if os.name == "nt" else "AF_UNIX"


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


def _run_with_timeout(
    fn: Callable[[], Any], timeout_s: float
) -> tuple[str, Any]:
    holder: dict[str, Any] = {}

    def _target() -> None:
        try:
            holder["value"] = fn()
        except BaseException as exc:  # noqa: BLE001 - fail open on any error
            holder["error"] = exc

    thread = threading.Thread(target=_target, daemon=True)
    thread.start()
    thread.join(timeout=max(0.001, float(timeout_s)))
    if thread.is_alive():
        return "timeout", None
    if "error" in holder:
        return "error", holder["error"]
    return "ok", holder.get("value")


class UserPluginDaemon:
    """Local IPC front door routing wire requests into a SessionManager."""

    def __init__(
        self,
        cfg: PluginConfig,
        *,
        max_workers: int = 8,
        request_timeout_s: float | None = None,
        evict_interval_s: float = DEFAULT_EVICT_INTERVAL_S,
        idle_scope_ttl_s: float = DEFAULT_IDLE_SCOPE_TTL_S,
        environ: Mapping[str, str] | None = None,
        semantic_factory: Callable[
            [PluginConfig, str, float], SemanticRuntime
        ]
        | None = None,
        session_manager: SessionManager | None = None,
    ) -> None:
        self.cfg = cfg
        self.address = effective_pipe_address(cfg)
        self.family = _family()
        self.max_workers = max(1, int(max_workers))
        self._request_timeout_s = (
            float(request_timeout_s)
            if request_timeout_s is not None
            else max(7.5, float(cfg.semantic_timeout_ms) / 1000.0 + 1.5)
        )
        self._evict_interval_s = float(evict_interval_s)
        self._idle_scope_ttl_s = max(0.0, float(idle_scope_ttl_s))
        self.session_manager = (
            session_manager
            if session_manager is not None
            else SessionManager(
                cfg,
                environ=environ,
                semantic_factory=semantic_factory,
            )
        )
        self._telemetry = TelemetryLogger(
            cfg.state_dir,
            redact=bool(cfg.rq5.get("redact_logs", True)),
        )
        self._started_at: float | None = None
        self._started_at_iso: str | None = None
        self._stop_event = threading.Event()
        self._ready_event = threading.Event()
        self._listener: Listener | None = None
        self._executor: ThreadPoolExecutor | None = None
        self._accept_thread: threading.Thread | None = None
        self._evict_thread: threading.Thread | None = None
        self._owns_runtime_files: bool = False
        self._prev_spill_root: str | None = None
        self._set_spill_root: str | None = None
        self._lifecycle_lock = threading.RLock()
        self._shutdown_lock = threading.Lock()
        self._sessions_closed = False

    # -- lifecycle ---------------------------------------------------------

    @property
    def is_running(self) -> bool:
        return self._listener is not None and not self._stop_event.is_set()

    def _activate(self) -> None:
        with self._lifecycle_lock:
            if self._listener is not None:
                return
            if os.name != "nt":
                socket_path = Path(self.address)
                socket_path.parent.mkdir(parents=True, exist_ok=True)
                existing_info = _read_daemon_info(self.cfg.state_dir)
                if existing_info is not None:
                    existing_pid = existing_info.get("pid")
                    existing_addr = existing_info.get("address")
                    same_target = (
                        existing_addr is None or existing_addr == self.address
                    )
                    if (
                        same_target
                        and isinstance(existing_pid, int)
                        and not isinstance(existing_pid, bool)
                        and _is_pid_alive(existing_pid)
                        and (
                            existing_pid != os.getpid()
                            or socket_path.exists()
                        )
                    ):
                        raise RuntimeError(
                            f"daemon_already_running:pid={existing_pid}"
                        )
                if socket_path.exists() or socket_path.is_symlink():
                    if _is_posix_socket_active(socket_path):
                        raise RuntimeError(
                            "daemon_already_running:socket_active"
                        )
                    try:
                        socket_path.unlink()
                    except OSError:
                        pass
            self._listener = Listener(
                self.address, family=self.family, backlog=64
            )
            self._executor = ThreadPoolExecutor(
                max_workers=self.max_workers,
                thread_name_prefix="user-plugin-daemon",
            )
            self._started_at = time.monotonic()
            self._started_at_iso = _utc_now_iso()
            self._sessions_closed = False
            self._stop_event.clear()
            self._ready_event.clear()
            self._prev_spill_root = os.environ.get("TOKENGUARD_SPILL_ROOT")
            spill_root = str(Path(self.cfg.state_dir) / "spills")
            os.environ["TOKENGUARD_SPILL_ROOT"] = spill_root
            self._set_spill_root = spill_root
            self._write_daemon_info()
            self._write_status_snapshot(running=True)
            self._owns_runtime_files = True
            if self._evict_interval_s > 0:
                evict_thread = threading.Thread(
                    target=self._evict_loop,
                    name="user-plugin-daemon-evict",
                    daemon=True,
                )
                self._evict_thread = evict_thread
                evict_thread.start()

    def _prune_stale_artifacts(
        self,
        *,
        now: float | None = None,
        audit_max_age_s: float = DEFAULT_AUDIT_TTL_S,
    ) -> tuple[int, int]:
        state = Path(self.cfg.state_dir)
        spills_removed = _prune_stale_files(
            state / "spills",
            self._idle_scope_ttl_s,
            now=now,
        )
        audit_removed = _prune_stale_files(
            state / "audit",
            audit_max_age_s,
            pattern="*.jsonl",
            now=now,
        )
        return spills_removed, audit_removed

    def _evict_loop(self) -> None:
        while not self._stop_event.wait(timeout=self._evict_interval_s):
            evict_fn = getattr(
                self.session_manager, "evict_idle_scopes", None
            )
            if callable(evict_fn):
                try:
                    evict_fn(self._idle_scope_ttl_s)
                except Exception:  # noqa: BLE001 - best effort maintenance
                    pass
            try:
                self._prune_stale_artifacts()
            except Exception:  # noqa: BLE001 - best effort maintenance
                pass

    def _write_status_snapshot(self, *, running: bool) -> None:
        try:
            snap = self.session_manager.status_snapshot()
            write_status_snapshot(
                self.cfg.state_dir,
                running=running,
                pid=os.getpid() if running else None,
                mode=snap["mode"],
                semantic_mode=snap["semantic_mode"],
            )
        except Exception:  # noqa: BLE001 - status snapshot is best effort
            pass

    def _write_daemon_info(self) -> None:
        snap = self.session_manager.status_snapshot()
        payload = {
            "pid": os.getpid(),
            "address": self.address,
            "state_dir": str(self.cfg.state_dir),
            "started_at": self._started_at_iso,
            "mode": snap["mode"],
            "semantic_mode": snap["semantic_mode"],
            "effective_preset": snap["effective_preset"],
        }
        atomic_write_json(
            daemon_info_path(self.cfg.state_dir), payload
        )

    def start_background(
        self, *, ready_timeout_s: float = 5.0
    ) -> "UserPluginDaemon":
        with self._lifecycle_lock:
            if self._listener is not None and (
                self._accept_thread is None
                or self._accept_thread.is_alive()
            ):
                return self
        self._activate()
        thread = threading.Thread(
            target=self._background_accept,
            name="user-plugin-daemon-accept",
            daemon=True,
        )
        self._accept_thread = thread
        thread.start()
        if not self._ready_event.wait(timeout=max(0.0, float(ready_timeout_s))):
            self.stop()
            raise TimeoutError("user_plugin_daemon_not_ready")
        return self

    def _background_accept(self) -> None:
        self._ready_event.set()
        self._accept_loop()

    def serve_forever(self) -> None:
        self._activate()
        self._ready_event.set()
        try:
            self._accept_loop()
        finally:
            self._shutdown_resources()

    def stop(self, timeout_s: float = 5.0) -> None:
        self._stop_event.set()
        with self._lifecycle_lock:
            listener = self._listener
        if listener is not None:
            try:
                wake = Client(self.address, family=self.family)
                try:
                    _send_frame(wake, {"host": "", "event": {}})
                    wake.poll(0.1)
                finally:
                    wake.close()
            except Exception:  # noqa: BLE001 - wake is best effort
                pass
            try:
                listener.close()
            except Exception:  # noqa: BLE001 - close is best effort
                pass
        thread = self._accept_thread
        if (
            thread is not None
            and thread is not threading.current_thread()
        ):
            thread.join(timeout=max(0.0, float(timeout_s)))
        evict_thread = self._evict_thread
        if (
            evict_thread is not None
            and evict_thread is not threading.current_thread()
        ):
            evict_thread.join(timeout=min(2.0, max(0.0, float(timeout_s))))
        self._finish_shutdown()

    def _shutdown_executor(self) -> None:
        with self._lifecycle_lock:
            executor = self._executor
            self._executor = None
            self._listener = None
        if executor is not None:
            try:
                executor.shutdown(wait=True, cancel_futures=True)
            except TypeError:  # pragma: no cover - older Python shapshots
                executor.shutdown(wait=True)
            except Exception:  # noqa: BLE001 - shutdown is best effort
                pass

    def _shutdown_resources(self) -> None:
        self._stop_event.set()
        with self._lifecycle_lock:
            listener = self._listener
            evict_thread = self._evict_thread
        if listener is not None:
            try:
                listener.close()
            except Exception:  # noqa: BLE001 - close is best effort
                pass
        if (
            evict_thread is not None
            and evict_thread is not threading.current_thread()
        ):
            evict_thread.join(timeout=2.0)
        self._finish_shutdown()

    def _finish_shutdown(self) -> None:
        # A control-plane stop can overlap serve_forever's finally block.
        with self._shutdown_lock:
            if self._sessions_closed:
                return
            self._close_sessions()
            self._sessions_closed = True

    def _close_sessions(self) -> None:
        self._shutdown_executor()
        record_summaries = getattr(
            self.session_manager, "record_active_session_summaries", None
        )
        if callable(record_summaries):
            try:
                record_summaries(reason="daemon_stop")
            except Exception:  # noqa: BLE001 - shutdown is best effort
                pass
        try:
            self.session_manager.close_all()
        except Exception:  # noqa: BLE001 - shutdown is best effort
            pass
        close = getattr(self.session_manager, "close", None)
        if callable(close):
            try:
                close()
            except Exception:  # noqa: BLE001 - shutdown is best effort
                pass
        with self._lifecycle_lock:
            self._listener = None
            self._accept_thread = None
            self._evict_thread = None
        self._remove_runtime_files()

    def _remove_runtime_files(self) -> None:
        with self._lifecycle_lock:
            if not self._owns_runtime_files:
                return
            self._owns_runtime_files = False
        try:
            info_path = daemon_info_path(self.cfg.state_dir)
            if info_path.exists():
                existing = _read_daemon_info(self.cfg.state_dir)
                other_live = (
                    existing is not None
                    and isinstance(existing.get("pid"), int)
                    and not isinstance(existing.get("pid"), bool)
                    and existing["pid"] != os.getpid()
                    and _is_pid_alive(existing["pid"])
                )
                if not other_live:
                    info_path.unlink()
        except OSError:
            pass
        self._write_status_snapshot(running=False)
        if (
            self._set_spill_root is not None
            and os.environ.get("TOKENGUARD_SPILL_ROOT")
            == self._set_spill_root
        ):
            if self._prev_spill_root is None:
                os.environ.pop("TOKENGUARD_SPILL_ROOT", None)
            else:
                os.environ["TOKENGUARD_SPILL_ROOT"] = self._prev_spill_root
        self._set_spill_root = None
        if os.name != "nt":
            try:
                socket_path = Path(self.address)
                if socket_path.exists() or socket_path.is_symlink():
                    socket_path.unlink()
            except OSError:
                pass

    # -- accept loop -------------------------------------------------------

    def _accept_loop(self) -> None:
        while not self._stop_event.is_set():
            listener = self._listener
            if listener is None:
                break
            try:
                conn = listener.accept()
            except (OSError, EOFError):
                if self._stop_event.is_set() or self._listener is None:
                    break
                continue
            if self._stop_event.is_set():
                try:
                    conn.close()
                except Exception:  # noqa: BLE001 - close is best effort
                    pass
                break
            executor = self._executor
            if executor is None:
                try:
                    conn.close()
                except Exception:  # noqa: BLE001 - close is best effort
                    pass
                break
            try:
                executor.submit(self._handle_connection, conn)
            except RuntimeError:
                try:
                    conn.close()
                except Exception:  # noqa: BLE001 - close is best effort
                    pass
                break

    # -- request handling --------------------------------------------------

    def _handle_connection(self, conn: Any) -> None:
        try:
            try:
                request = _recv_frame(conn)
            except Exception:  # noqa: BLE001 - malformed frame
                try:
                    _send_frame(
                        conn,
                        {
                            "seq": 0,
                            "body": {},
                            "delivery_ids": [],
                            "error": "invalid_payload",
                        },
                    )
                except Exception:  # noqa: BLE001 - connection gone
                    pass
                return

            host = request.get("host")
            event = request.get("event")
            if host == "" and (event is None or event == {}):
                return

            if host == "__control__" or isinstance(
                request.get("control"), Mapping
            ):
                response, should_stop = self._handle_control(request)
                try:
                    _send_frame(conn, response)
                except Exception:  # noqa: BLE001 - connection gone
                    pass
                if should_stop:
                    threading.Thread(
                        target=self.stop,
                        kwargs={"timeout_s": 5.0},
                        name="user-plugin-daemon-stop",
                        daemon=True,
                    ).start()
                return

            if not isinstance(host, str) or not isinstance(event, Mapping):
                try:
                    _send_frame(
                        conn,
                        {
                            "seq": 0,
                            "body": {},
                            "delivery_ids": [],
                            "error": "invalid_payload",
                        },
                    )
                except Exception:  # noqa: BLE001 - connection gone
                    pass
                return

            response = self._run_event_request(host, event)
            try:
                _send_frame(conn, response)
            except Exception:  # noqa: BLE001 - connection gone
                pass
        finally:
            try:
                conn.close()
            except Exception:  # noqa: BLE001 - close is best effort
                pass

    def _uptime_s(self) -> float:
        if self._started_at is None:
            return 0.0
        return round(time.monotonic() - self._started_at, 3)

    def _handle_control(
        self, request: Mapping[str, Any]
    ) -> tuple[dict[str, Any], bool]:
        raw_ctrl = request.get("control")
        if isinstance(raw_ctrl, Mapping):
            ctrl = raw_ctrl
        else:
            fallback = request.get("event")
            ctrl = fallback if isinstance(fallback, Mapping) else {}
        cmd = str(ctrl.get("cmd") or "").strip().lower()

        if cmd == "ping":
            snap = self.session_manager.status_snapshot()
            return (
                {
                    "seq": 0,
                    "body": {
                        "ok": True,
                        "pid": os.getpid(),
                        "uptime_s": self._uptime_s(),
                        "mode": snap["mode"],
                        "semantic_mode": snap["semantic_mode"],
                    },
                    "delivery_ids": [],
                },
                False,
            )
        if cmd == "status":
            snap = self.session_manager.status_snapshot()
            body = {
                **snap,
                "fail_open_summary": read_fail_open_summary(
                    self.cfg.state_dir
                ),
                "pid": os.getpid(),
                "address": self.address,
                "uptime_s": self._uptime_s(),
                "started_at": self._started_at_iso,
                "ok": True,
            }
            return (
                {"seq": 0, "body": body, "delivery_ids": []},
                False,
            )
        if cmd == "set_mode":
            try:
                snap = self.session_manager.set_mode(
                    str(ctrl.get("mode") or "")
                )
            except ValueError as exc:
                return (
                    {
                        "seq": 0,
                        "body": {"ok": False, "error": str(exc)},
                        "delivery_ids": [],
                    },
                    False,
                )
            except Exception as exc:  # noqa: BLE001 - report cleanly
                return (
                    {
                        "seq": 0,
                        "body": {
                            "ok": False,
                            "error": f"{type(exc).__name__}",
                        },
                        "delivery_ids": [],
                    },
                    False,
                )
            self.cfg = dataclasses.replace(
                self.cfg, mode=snap["mode"]
            )
            try:
                self._write_daemon_info()
            except Exception:  # noqa: BLE001 - info refresh best effort
                pass
            self._write_status_snapshot(running=True)
            return (
                {"seq": 0, "body": {"ok": True, **snap}, "delivery_ids": []},
                False,
            )
        if cmd == "shutdown":
            return (
                {
                    "seq": 0,
                    "body": {"ok": True, "stopping": True},
                    "delivery_ids": [],
                },
                True,
            )
        return (
            {
                "seq": 0,
                "body": {"ok": False, "error": f"unknown_cmd:{cmd}"},
                "delivery_ids": [],
            },
            False,
        )

    @staticmethod
    def _neutral_for(host: str, event: Mapping[str, Any]) -> dict[str, Any]:
        try:
            return neutral_wire_envelope(host, event, seq=0)
        except Exception:  # noqa: BLE001 - fail open
            return {"seq": 0, "body": {}, "delivery_ids": []}

    def _log_fail_open(
        self,
        host: Any,
        event: Mapping[str, Any],
        reason: str,
        latency_ms: float,
    ) -> None:
        try:
            self._telemetry.log_event(
                {
                    "event_type": "fail_open",
                    "fail_open_reason": reason,
                    "host": host if isinstance(host, str) else None,
                    "latency_ms": latency_ms,
                }
            )
        except Exception:  # noqa: BLE001 - telemetry is best effort
            pass

    def _run_event_request(
        self, host: str, event: Mapping[str, Any]
    ) -> dict[str, Any]:
        t0 = time.monotonic()
        status, value = _run_with_timeout(
            lambda: self.session_manager.handle_wire_request(host, event),
            self._request_timeout_s,
        )
        latency_ms = round((time.monotonic() - t0) * 1000.0, 3)
        if status == "timeout":
            self._log_fail_open(
                host, event, "request_timeout", latency_ms
            )
            return self._neutral_for(host, event)
        if status == "error":
            reason = f"daemon_error:{type(value).__name__}"
            self._log_fail_open(host, event, reason, latency_ms)
            return self._neutral_for(host, event)
        if isinstance(value, Mapping):
            return dict(value)
        return self._neutral_for(host, event)


def send_control_request(
    state_dir: Path | str,
    cmd: str,
    *,
    payload: Mapping[str, Any] | None = None,
    pipe_name: str | None = None,
    timeout_ms: int = 1500,
) -> dict[str, Any]:
    """Send one control-plane command to a running daemon."""

    state = Path(state_dir)
    if isinstance(pipe_name, str) and pipe_name.strip():
        address = pipe_name.strip()
    else:
        address = compute_pipe_address(state)
    if (
        isinstance(timeout_ms, bool)
        or not isinstance(timeout_ms, int)
        or timeout_ms <= 0
    ):
        raise ValueError("timeout_ms must be a positive integer")
    request: dict[str, Any] = {
        "host": "__control__",
        "event": {"cmd": cmd, **(dict(payload) if payload else {})},
    }
    family = _family()
    try:
        conn = Client(address, family=family)
    except OSError:
        raise
    except Exception as exc:  # noqa: BLE001 - normalize connect faults
        raise OSError(f"control_connect_failed: {exc}") from exc
    try:
        _send_frame(conn, request)
        if not conn.poll(timeout_ms / 1000.0):
            raise TimeoutError("control_request_timeout")
        response = _recv_frame(conn)
    finally:
        try:
            conn.close()
        except Exception:  # noqa: BLE001 - close is best effort
            pass
    if not isinstance(response, dict):
        raise ValueError("control_response_not_object")
    return response


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m src.harness.user_plugin.daemon"
    )
    parser.add_argument("--state-dir", required=True)
    parser.add_argument("--max-workers", type=int, default=8)
    parser.add_argument("--pipe-name", default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    cfg = load_config(args.state_dir)
    if isinstance(args.pipe_name, str) and args.pipe_name.strip():
        cfg = dataclasses.replace(cfg, pipe_name=args.pipe_name.strip())
    daemon = UserPluginDaemon(
        cfg, max_workers=max(1, int(args.max_workers))
    )

    def _handle_signal(_signum: int, _frame: Any) -> None:
        daemon.stop()

    for signal_name in ("SIGINT", "SIGTERM"):
        sig = getattr(signal, signal_name, None)
        if sig is None:
            continue
        try:
            signal.signal(sig, _handle_signal)
        except (ValueError, OSError, RuntimeError):
            pass
    daemon.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "MAX_FRAME_BYTES",
    "UserPluginDaemon",
    "main",
    "send_control_request",
]
