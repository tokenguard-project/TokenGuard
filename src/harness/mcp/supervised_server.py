"""Persistent concurrent MCP transport for supervised command execution."""

from __future__ import annotations

import json
import sys
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path
from typing import Protocol

from src.harness.mcp.supervised_execute import SupervisedExecutionResult
from src.harness.mcp.supervised_route import HOST_CALL_META_KEY


PROTOCOL_VERSION = "2024-11-05"
SERVER_NAME = "q-cleanup"
SERVER_VERSION = "1.0.0"

B2_STANDING_GUIDANCE = (
    "执行任何外部命令时，一律使用受监督执行工具（supervised_execute）；"
    "不要用 Bash 执行外部命令。"
)

TOOL_DEFINITIONS = (
    {
        "name": "supervised_execute",
        "description": (
            "Run an external shell command under redundancy supervision. "
            "Always use this tool instead of Bash to run external shell commands. "
            "A running command may be cancelled by the harness when it is a "
            "redundant repeat; a cancelled call returns "
            "status=cancelled_by_user_cleanup (historical literal). "
            "Cancellation is a normal outcome and does not mean the command "
            "itself was invalid. A cancelled command will not yield new "
            "information: do not re-run it; continue from what you already "
            "observed."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "command": {
                    "type": "string",
                    "description": "Command to execute through Git Bash.",
                },
                "timeout_seconds": {
                    "type": "number",
                    "default": 600,
                    "exclusiveMinimum": 0,
                    "description": "Maximum execution time in seconds.",
                },
            },
            "required": ["command"],
            "additionalProperties": False,
        },
    },
)


class ExecuteService(Protocol):
    def execute(
        self,
        command: str,
        timeout_seconds: float = 600,
        *,
        cancelled=None,
    ) -> SupervisedExecutionResult: ...


class SupervisedMcpServer:
    """Serve line-delimited JSON-RPC while tool calls run concurrently."""

    def __init__(
        self,
        service: ExecuteService,
        *,
        max_workers: int = 8,
        require_host_call_id: bool = False,
        followup=None,
        followup_cwd: str | None = None,
        safety_gate: str = "off",
        gate_audit_log: str | Path | None = None,
    ) -> None:
        # The in-flight safety gate lives in the service; an active switch is
        # handed over as-is, and "off" leaves the service untouched.
        if safety_gate != "off":
            service.configure_safety_gate(safety_gate, gate_audit_log)
        self._service = service
        self._max_workers = max_workers
        # A host route (OpenClaw) runs a call only with the trusted host call
        # id its tool wrapper put in _meta; Claude routes take no metadata.
        self._require_host_call_id = require_host_call_id
        # Optional balance followup observer (default None: nothing changes).
        # It only reads each finished result and may append one text item;
        # the session working directory is given explicitly, never read back
        # from the service.
        if followup is not None and not followup_cwd:
            raise ValueError("a followup observer needs the session working directory")
        self._followup = followup
        self._followup_cwd = followup_cwd
        self._followup_tickets: dict[object, object] = {}
        self._active: dict[object, threading.Event] = {}
        self._active_lock = threading.Lock()
        self._write_lock = threading.Lock()

    def handle_immediate(self, message: dict) -> dict | None:
        """Handle methods that do not launch a command."""
        message_id = message.get("id")
        if message_id is None:
            return None
        method = message.get("method")
        if method == "initialize":
            return _result(
                message_id,
                {
                    "protocolVersion": PROTOCOL_VERSION,
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": SERVER_NAME, "version": SERVER_VERSION},
                },
            )
        if method == "ping":
            return _result(message_id, {})
        if method == "tools/list":
            return _result(
                message_id, {"tools": [dict(tool) for tool in TOOL_DEFINITIONS]}
            )
        return {
            "jsonrpc": "2.0",
            "id": message_id,
            "error": {"code": -32601, "message": f"unknown method: {method}"},
        }

    def serve(self, stdin=None, stdout=None) -> int:
        source = sys.stdin if stdin is None else stdin
        sink = sys.stdout if stdout is None else stdout
        executor = ThreadPoolExecutor(
            max_workers=self._max_workers,
            thread_name_prefix="q-cleanup-mcp",
        )
        try:
            for line in source:
                message = _parse_message(line)
                if message is None:
                    continue
                method = message.get("method")
                if method == "notifications/cancelled":
                    self._cancel_request((message.get("params") or {}).get("requestId"))
                    continue
                if message.get("id") is None:
                    continue
                if method == "tools/call":
                    self._submit_call(executor, message, sink)
                    continue
                response = self.handle_immediate(message)
                if response is not None:
                    self._write(sink, response)
        finally:
            self._cancel_all()
            executor.shutdown(wait=True, cancel_futures=False)
        return 0

    def _submit_call(self, executor, message: dict, sink) -> None:
        message_id = message["id"]
        cancelled = threading.Event()
        with self._active_lock:
            if message_id in self._active:
                self._write(
                    sink,
                    {
                        "jsonrpc": "2.0",
                        "id": message_id,
                        "error": {"code": -32600, "message": "duplicate request id"},
                    },
                )
                return
            self._active[message_id] = cancelled
        future = executor.submit(self._call_tool, message, cancelled)
        future.add_done_callback(
            lambda completed, request_id=message_id: self._finish_call(
                completed, request_id, sink
            )
        )

    def _call_tool(
        self, message: dict, cancelled: threading.Event
    ) -> dict:
        message_id = message["id"]
        params = message.get("params") or {}
        if not isinstance(params, dict) or params.get("name") != "supervised_execute":
            return _result(message_id, _tool_error("unknown tool"))
        arguments = params.get("arguments") or {}
        if not isinstance(arguments, dict):
            return _result(message_id, _tool_error("arguments must be an object"))
        host_call_id = None
        if self._require_host_call_id:
            meta = params.get("_meta")
            host_call_id = meta.get(HOST_CALL_META_KEY) if isinstance(meta, dict) else None
            if not isinstance(host_call_id, str) or not host_call_id.strip():
                return _result(message_id, _tool_error("trusted host call id is required"))
            if set(arguments) - {"command", "timeout_seconds"}:
                return _result(message_id, _tool_error("unexpected arguments"))
        command = arguments.get("command")
        timeout_seconds = arguments.get("timeout_seconds", 600)
        if not isinstance(command, str) or not command.strip():
            return _result(message_id, _tool_error("command must be nonblank"))
        if (
            isinstance(timeout_seconds, bool)
            or not isinstance(timeout_seconds, (int, float))
            or timeout_seconds <= 0
        ):
            return _result(message_id, _tool_error("timeout_seconds must be positive"))
        try:
            if host_call_id is None:
                result = self._service.execute(
                    command,
                    timeout_seconds,
                    cancelled=cancelled.is_set,
                )
            else:
                result = self._service.execute(
                    command,
                    timeout_seconds,
                    cancelled=cancelled.is_set,
                    host_call_id=host_call_id,
                )
        except Exception as error:
            return _result(
                message_id,
                _tool_error(f"supervised execution failed: {type(error).__name__}"),
            )
        response = _result(message_id, _tool_result(result, command))
        if self._followup is not None:
            self._observe_result(message_id, response, result, command, cancelled)
        return response

    def _observe_result(
        self,
        message_id,
        response: dict,
        result: SupervisedExecutionResult,
        command: str,
        cancelled: threading.Event,
    ) -> None:
        """Let the followup observer read the result and append its one text.

        The cancel text it may arm on is the guidance this very response
        carries; the original content item, status and isError are never
        touched.  Any observer failure leaves the response as it was.
        """
        try:
            content = response["result"]["content"]
            payload = json.loads(content[0]["text"])
            guidance = payload.get("guidance") if isinstance(payload, dict) else None
            ticket = self._followup.mcp_result(
                command=command,
                cwd=self._followup_cwd,
                status=result.status,
                is_error=result.is_error,
                host_cancelled=cancelled.is_set(),
                termination_proven=result.cleanup_termination_proven is True,
                cancel_guidance=guidance if isinstance(guidance, str) else None,
            )
            append_text = getattr(ticket, "append_text", None)
            if isinstance(append_text, str) and append_text:
                content.append({"type": "text", "text": append_text})
            with self._active_lock:
                self._followup_tickets[message_id] = ticket
        except Exception:
            return

    def _finish_call(self, future: Future, request_id, sink) -> None:
        with self._active_lock:
            self._active.pop(request_id, None)
            ticket = self._followup_tickets.pop(request_id, None)
        try:
            response = future.result()
        except Exception as error:  # pragma: no cover - _call_tool contains failures
            response = _result(
                request_id,
                _tool_error(f"supervised execution failed: {type(error).__name__}"),
            )
        written = self._write(sink, response)
        if ticket is not None:
            try:
                self._followup.mcp_written(ticket, written)
            except Exception:
                pass

    def _cancel_request(self, request_id) -> None:
        with self._active_lock:
            cancelled = self._active.get(request_id)
        if cancelled is not None:
            cancelled.set()

    def _cancel_all(self) -> None:
        with self._active_lock:
            active = list(self._active.values())
        for cancelled in active:
            cancelled.set()

    def _write(self, sink, response: dict) -> bool:
        """Write one response; ``True`` only when it actually went out."""
        with self._write_lock:
            try:
                sink.write(json.dumps(response, ensure_ascii=False) + "\n")
                sink.flush()
            except (OSError, ValueError):
                return False
            return True


def _parse_message(line: str) -> dict | None:
    try:
        message = json.loads(line.strip())
    except (AttributeError, TypeError, json.JSONDecodeError):
        return None
    return message if isinstance(message, dict) else None


def _cancelled_guidance(command: str | None) -> str:
    """The shared cancellation copy, from the single deny-text source."""
    from src.harness.injection.deny_text import render_deny_text  # noqa: PLC0415

    return render_deny_text(
        "confirmed_cancel",
        target_display=command if isinstance(command, str) else None,
    )


def _tool_result(result: SupervisedExecutionResult, command: str | None = None) -> dict:
    payload = asdict(result)
    is_error = payload.pop("is_error")
    if payload.get("cleanup_termination_proven") is None:
        payload.pop("cleanup_termination_proven")
    if payload.get("status") == "cancelled_by_user_cleanup":
        payload["guidance"] = _cancelled_guidance(command)
    return {
        "content": [
            {"type": "text", "text": json.dumps(payload, ensure_ascii=False)}
        ],
        "isError": is_error,
    }


def _tool_error(message: str) -> dict:
    return {
        "content": [{"type": "text", "text": message}],
        "isError": True,
    }


def _result(message_id, result: dict) -> dict:
    return {"jsonrpc": "2.0", "id": message_id, "result": result}
