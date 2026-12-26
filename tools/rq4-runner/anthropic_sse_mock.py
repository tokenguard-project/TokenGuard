"""Local 127.0.0.1 Anthropic SSE mock server and strict mock-only env guard (S1-07).

This module guarantees zero real Anthropic/Claude API calls during local E2E
verification:
- Binds strictly to ``127.0.0.1`` on an ephemeral or configured port.
- Clears HTTP/HTTPS/ALL proxy variables and rejects spoofed URLs or non-mock keys.
- Verifies that a prior ``Read`` tool result actually appeared in a subsequent
  ``/v1/messages`` request body before marking that ``tool_use_id`` visible
  (never hardcoding ``visible=True``).
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import threading
from typing import Any, Callable, Mapping
from urllib.parse import urlsplit

_PROXY_ENV_KEYS = (
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "ALL_PROXY",
    "NO_PROXY",
    "http_proxy",
    "https_proxy",
    "all_proxy",
    "no_proxy",
)

_DEFAULT_API_KEY = "rq4-local-mock-claude-key"
_DEFAULT_FINAL_TEXT = (
    "Verified target file after checking tool output; analysis complete."
)


@dataclass(frozen=True)
class ObservedToolResult:
    """One ``tool_result`` observed in an incoming ``/v1/messages`` request."""

    tool_use_id: str
    is_error: bool
    content_text: str
    content_sha256: str
    request_index: int
    visible: bool


def _extract_result_text(content: object) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, Mapping):
                text = item.get("text")
                if isinstance(text, str):
                    parts.append(text)
                else:
                    parts.append(
                        json.dumps(
                            dict(item),
                            ensure_ascii=False,
                            sort_keys=True,
                            default=str,
                        )
                    )
        return "\n".join(parts)
    if content is None:
        return ""
    return json.dumps(content, ensure_ascii=False, sort_keys=True, default=str)


def _extract_system_text(system_field: object) -> str:
    if isinstance(system_field, str):
        return system_field
    if isinstance(system_field, list):
        parts: list[str] = []
        for item in system_field:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, Mapping) and isinstance(item.get("text"), str):
                parts.append(str(item["text"]))
        return "\n".join(parts)
    return ""


def _is_auxiliary_probe(body: Mapping[str, Any]) -> bool:
    """Detect lightweight non-task classifier/title probes from Claude CLI."""

    max_tokens = body.get("max_tokens")
    if isinstance(max_tokens, int) and not isinstance(max_tokens, bool) and max_tokens <= 4:
        return True
    system_text = _extract_system_text(body.get("system")).casefold()
    probe_markers = (
        "5-10 word title",
        "conversation title",
        "new_file_title",
        "is_new_topic",
        "command_prefix",
        "extract any file paths",
    )
    if any(marker in system_text for marker in probe_markers):
        return True
    return False


def assert_claude_mock_only_env(
    env: Mapping[str, str],
    *,
    expected_port: int | None = None,
) -> None:
    """Strictly verify Claude CLI env can talk ONLY to local 127.0.0.1 mock."""

    raw_url = str(env.get("ANTHROPIC_BASE_URL") or "").strip()
    if not raw_url:
        raise ValueError("ANTHROPIC_BASE_URL must be set to http://127.0.0.1:<port>")
    parsed = urlsplit(raw_url)
    if parsed.scheme != "http":
        raise ValueError(f"ANTHROPIC_BASE_URL must use http scheme: {raw_url!r}")
    if parsed.hostname != "127.0.0.1":
        raise ValueError(
            f"ANTHROPIC_BASE_URL host must be exact 127.0.0.1: {raw_url!r}"
        )
    if parsed.username is not None or parsed.password is not None:
        raise ValueError(f"ANTHROPIC_BASE_URL must not carry userinfo: {raw_url!r}")
    if parsed.port is None:
        raise ValueError(f"ANTHROPIC_BASE_URL must include explicit port: {raw_url!r}")
    if expected_port is not None and parsed.port != expected_port:
        raise ValueError(
            f"ANTHROPIC_BASE_URL port {parsed.port} != expected {expected_port}"
        )
    if parsed.path not in {"", "/"} or parsed.query or parsed.fragment:
        raise ValueError(f"ANTHROPIC_BASE_URL must have root path only: {raw_url!r}")

    for proxy_key in (
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
        "http_proxy",
        "https_proxy",
        "all_proxy",
    ):
        if str(env.get(proxy_key) or "").strip():
            raise ValueError(f"proxy variable {proxy_key} must be unset/empty")

    api_key = str(env.get("ANTHROPIC_API_KEY") or "").strip()
    if not api_key.startswith("rq4-local-mock-"):
        raise ValueError(
            "ANTHROPIC_API_KEY must use rq4-local-mock-* dummy prefix"
        )
    if str(env.get("CLAUDE_CODE_USE_BEDROCK") or "").strip() == "1":
        raise ValueError("CLAUDE_CODE_USE_BEDROCK must not be enabled")
    if str(env.get("CLAUDE_CODE_USE_VERTEX") or "").strip() == "1":
        raise ValueError("CLAUDE_CODE_USE_VERTEX must not be enabled")


def build_claude_mock_env(
    base_env: Mapping[str, str],
    *,
    base_url: str,
    claude_config_dir: Path,
    home_dir: Path | None = None,
    api_key: str = _DEFAULT_API_KEY,
    extra_env: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Construct an isolated environment dict locked to local Anthropic mock."""

    env = dict(base_env)
    for key in _PROXY_ENV_KEYS:
        env.pop(key, None)
    for key in (
        "ANTHROPIC_AUTH_TOKEN",
        "ANTHROPIC_CUSTOM_HEADERS",
        "CLAUDE_CODE_USE_BEDROCK",
        "CLAUDE_CODE_USE_VERTEX",
        "CLAUDE_CODE_USE_FOUNDRY",
    ):
        env.pop(key, None)

    claude_config_dir = Path(claude_config_dir)
    claude_config_dir.mkdir(parents=True, exist_ok=True)

    env["ANTHROPIC_BASE_URL"] = base_url.rstrip("/")
    env["ANTHROPIC_API_KEY"] = api_key
    env["CLAUDE_CONFIG_DIR"] = str(claude_config_dir)
    env["CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC"] = "1"
    env["DISABLE_TELEMETRY"] = "1"
    env["DISABLE_ERROR_REPORTING"] = "1"
    env["DISABLE_AUTOUPDATER"] = "1"
    env["CLAUDE_CODE_DISABLE_AUTO_MEMORY"] = "1"

    if home_dir is not None:
        home_path = Path(home_dir)
        home_path.mkdir(parents=True, exist_ok=True)
        app_data = home_path / "AppData" / "Roaming"
        local_app_data = home_path / "AppData" / "Local"
        app_data.mkdir(parents=True, exist_ok=True)
        local_app_data.mkdir(parents=True, exist_ok=True)
        env["HOME"] = str(home_path)
        env["USERPROFILE"] = str(home_path)
        env["APPDATA"] = str(app_data)
        env["LOCALAPPDATA"] = str(local_app_data)

    if extra_env:
        env.update(dict(extra_env))

    parsed = urlsplit(env["ANTHROPIC_BASE_URL"])
    assert_claude_mock_only_env(env, expected_port=parsed.port)
    return env


class AnthropicSseMockServer:
    """Deterministic local Anthropic ``/v1/messages`` SSE + JSON mock server."""

    def __init__(
        self,
        *,
        target_file: str,
        final_text: str = _DEFAULT_FINAL_TEXT,
        followup_question_text: str | None = None,
        write_tool_call: dict[str, Any] | None = None,
        on_tool_result_observed: Callable[[str, ObservedToolResult], None] | None = None,
    ) -> None:
        self._target_file = target_file
        self._final_text = final_text
        self._followup_question_text = followup_question_text
        self._write_tool_call = dict(write_tool_call) if write_tool_call else None
        self._on_tool_result_observed = on_tool_result_observed

        self._lock = threading.Lock()
        self._requests: list[dict[str, Any]] = []
        self._observed_results: dict[str, ObservedToolResult] = {}
        self._denied_tool_use_ids: list[str] = []
        self._unexpected_paths: list[str] = []
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self._msg_seq = 0

    @property
    def port(self) -> int:
        if self._server is None:
            raise RuntimeError("AnthropicSseMockServer has not been started")
        return int(self._server.server_address[1])

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    @property
    def requests(self) -> list[dict[str, Any]]:
        with self._lock:
            return list(self._requests)

    @property
    def denied_tool_use_ids(self) -> list[str]:
        with self._lock:
            return list(self._denied_tool_use_ids)

    @property
    def unexpected_paths(self) -> list[str]:
        with self._lock:
            return list(self._unexpected_paths)

    def get_observed_result(self, tool_use_id: str) -> ObservedToolResult | None:
        with self._lock:
            return self._observed_results.get(tool_use_id)

    def is_tool_result_visible(self, tool_use_id: str) -> bool:
        with self._lock:
            rec = self._observed_results.get(tool_use_id)
            return bool(rec is not None and rec.visible)

    def start(self) -> AnthropicSseMockServer:
        if self._server is not None:
            return self
        parent = self

        class _Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: object) -> None:  # noqa: A002
                return

            def do_GET(self) -> None:  # noqa: N802
                path = urlsplit(self.path).path
                if path in {"/health", "/"}:
                    payload = json.dumps({"status": "ok"}).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)
                    return
                with parent._lock:
                    parent._unexpected_paths.append(f"GET {path}")
                self.send_response(404)
                self.send_header("Content-Length", "0")
                self.end_headers()

            def do_POST(self) -> None:  # noqa: N802
                path = urlsplit(self.path).path
                length = int(self.headers.get("Content-Length") or "0")
                raw_body = self.rfile.read(length) if length > 0 else b"{}"
                try:
                    body = json.loads(raw_body.decode("utf-8"))
                except json.JSONDecodeError:
                    self.send_response(400)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return

                if path == "/v1/messages/count_tokens":
                    resp = json.dumps({"input_tokens": 128}).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(resp)))
                    self.end_headers()
                    self.wfile.write(resp)
                    return

                if path == "/api/event_logging/batch":
                    resp = b"{}"
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(resp)))
                    self.end_headers()
                    self.wfile.write(resp)
                    return

                if path != "/v1/messages":
                    with parent._lock:
                        parent._unexpected_paths.append(f"POST {path}")
                    self.send_response(404)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return

                plan = parent._process_messages_request(body)
                if body.get("stream", False):
                    sse_bytes = parent._render_sse(plan).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Connection", "close")
                    self.send_header("Content-Length", str(len(sse_bytes)))
                    self.end_headers()
                    self.wfile.write(sse_bytes)
                    self.wfile.flush()
                else:
                    msg_bytes = json.dumps(
                        parent._render_json_message(plan), ensure_ascii=False
                    ).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Connection", "close")
                    self.send_header("Content-Length", str(len(msg_bytes)))
                    self.end_headers()
                    self.wfile.write(msg_bytes)
                    self.wfile.flush()

        server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        thread = threading.Thread(
            target=server.serve_forever,
            name="rq4-anthropic-sse-mock",
            daemon=True,
        )
        self._server = server
        self._thread = thread
        thread.start()
        return self

    def stop(self) -> None:
        server = self._server
        thread = self._thread
        self._server = None
        self._thread = None
        if server is not None:
            server.shutdown()
            server.server_close()
        if thread is not None and thread.is_alive():
            thread.join(timeout=2.0)

    def __enter__(self) -> AnthropicSseMockServer:
        return self.start()

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.stop()

    def _record_observed_tool_results(
        self, messages: object, request_index: int
    ) -> list[tuple[str, ObservedToolResult]]:
        newly_observed: list[tuple[str, ObservedToolResult]] = []
        if not isinstance(messages, list):
            return newly_observed
        for msg in messages:
            if not isinstance(msg, Mapping) or msg.get("role") != "user":
                continue
            content = msg.get("content")
            if not isinstance(content, list):
                continue
            for block in content:
                if not isinstance(block, Mapping):
                    continue
                if block.get("type") != "tool_result":
                    continue
                tool_use_id = str(block.get("tool_use_id") or "").strip()
                if not tool_use_id:
                    continue
                is_error = bool(block.get("is_error"))
                text = _extract_result_text(block.get("content"))
                digest = hashlib.sha256(
                    text.encode("utf-8", "surrogatepass")
                ).hexdigest()
                visible = not is_error
                rec = ObservedToolResult(
                    tool_use_id=tool_use_id,
                    is_error=is_error,
                    content_text=text,
                    content_sha256=digest,
                    request_index=request_index,
                    visible=visible,
                )
                prev = self._observed_results.get(tool_use_id)
                if prev is None:
                    self._observed_results[tool_use_id] = rec
                    if is_error and tool_use_id not in self._denied_tool_use_ids:
                        self._denied_tool_use_ids.append(tool_use_id)
                    newly_observed.append((tool_use_id, rec))
        return newly_observed

    def _has_tool_result(self, messages: object, tool_use_id: str) -> bool:
        if not isinstance(messages, list):
            return False
        for msg in messages:
            if not isinstance(msg, Mapping):
                continue
            content = msg.get("content")
            if not isinstance(content, list):
                continue
            for block in content:
                if (
                    isinstance(block, Mapping)
                    and block.get("type") == "tool_result"
                    and block.get("tool_use_id") == tool_use_id
                ):
                    return True
        return False

    def _has_user_text(self, messages: object, needle: str) -> bool:
        if not isinstance(messages, list):
            return False
        for msg in messages:
            if not isinstance(msg, Mapping) or msg.get("role") != "user":
                continue
            content = msg.get("content")
            if isinstance(content, str) and needle in content:
                return True
            if isinstance(content, list):
                for block in content:
                    if (
                        isinstance(block, Mapping)
                        and block.get("type") == "text"
                        and needle in str(block.get("text") or "")
                    ):
                        return True
        return False

    def _process_messages_request(self, body: Mapping[str, Any]) -> dict[str, Any]:
        callbacks: list[tuple[str, ObservedToolResult]] = []
        with self._lock:
            req_idx = len(self._requests)
            self._requests.append(dict(body))
            self._msg_seq += 1
            msg_id = f"msg_mock_{self._msg_seq:04d}"
            model = str(body.get("model") or "claude-sonnet-4-5-mock")
            messages = body.get("messages")
            callbacks = self._record_observed_tool_results(messages, req_idx)

            if _is_auxiliary_probe(body):
                plan: dict[str, Any] = {
                    "id": msg_id,
                    "model": model,
                    "kind": "text",
                    "text": "ok",
                    "input_tokens": 16,
                    "output_tokens": 4,
                }
            elif not self._has_tool_result(messages, "toolu_mock_read_1"):
                plan = {
                    "id": msg_id,
                    "model": model,
                    "kind": "tool_use",
                    "tool_use_id": "toolu_mock_read_1",
                    "tool_name": "Read",
                    "tool_input": {"file_path": self._target_file},
                    "input_tokens": 120,
                    "output_tokens": 45,
                }
            elif not self._has_tool_result(messages, "toolu_mock_read_2"):
                plan = {
                    "id": msg_id,
                    "model": model,
                    "kind": "tool_use",
                    "tool_use_id": "toolu_mock_read_2",
                    "tool_name": "Read",
                    "tool_input": {"file_path": self._target_file},
                    "input_tokens": 240,
                    "output_tokens": 45,
                }
            elif (
                self._write_tool_call is not None
                and not self._has_tool_result(messages, "toolu_mock_write_1")
            ):
                plan = {
                    "id": msg_id,
                    "model": model,
                    "kind": "tool_use",
                    "tool_use_id": "toolu_mock_write_1",
                    "tool_name": str(self._write_tool_call.get("name") or "Write"),
                    "tool_input": dict(self._write_tool_call.get("input") or {}),
                    "input_tokens": 300,
                    "output_tokens": 55,
                }
            elif (
                self._followup_question_text is not None
                and not self._has_user_text(
                    messages, "请按初始需求自行决定并给出完整分析与方案"
                )
            ):
                plan = {
                    "id": msg_id,
                    "model": model,
                    "kind": "text",
                    "text": self._followup_question_text,
                    "input_tokens": 320,
                    "output_tokens": 24,
                }
            else:
                plan = {
                    "id": msg_id,
                    "model": model,
                    "kind": "text",
                    "text": self._final_text,
                    "input_tokens": 360,
                    "output_tokens": 32,
                }

        if self._on_tool_result_observed is not None:
            for tid, rec in callbacks:
                self._on_tool_result_observed(tid, rec)
        return plan

    @staticmethod
    def _render_json_message(plan: Mapping[str, Any]) -> dict[str, Any]:
        if plan["kind"] == "tool_use":
            content = [
                {
                    "type": "tool_use",
                    "id": plan["tool_use_id"],
                    "name": plan["tool_name"],
                    "input": plan["tool_input"],
                }
            ]
            stop_reason = "tool_use"
        else:
            content = [{"type": "text", "text": plan["text"]}]
            stop_reason = "end_turn"
        return {
            "id": plan["id"],
            "type": "message",
            "role": "assistant",
            "model": plan["model"],
            "content": content,
            "stop_reason": stop_reason,
            "stop_sequence": None,
            "usage": {
                "input_tokens": plan["input_tokens"],
                "output_tokens": plan["output_tokens"],
            },
        }

    @staticmethod
    def _render_sse(plan: Mapping[str, Any]) -> str:
        chunks: list[str] = []

        def emit(event_name: str, data: Mapping[str, Any]) -> None:
            payload = json.dumps(data, ensure_ascii=False)
            chunks.append(f"event: {event_name}\ndata: {payload}\n\n")

        emit(
            "message_start",
            {
                "type": "message_start",
                "message": {
                    "id": plan["id"],
                    "type": "message",
                    "role": "assistant",
                    "model": plan["model"],
                    "content": [],
                    "stop_reason": None,
                    "stop_sequence": None,
                    "usage": {
                        "input_tokens": plan["input_tokens"],
                        "cache_creation_input_tokens": 0,
                        "cache_read_input_tokens": 0,
                        "output_tokens": 1,
                    },
                },
            },
        )
        if plan["kind"] == "tool_use":
            emit(
                "content_block_start",
                {
                    "type": "content_block_start",
                    "index": 0,
                    "content_block": {
                        "type": "tool_use",
                        "id": plan["tool_use_id"],
                        "name": plan["tool_name"],
                        "input": {},
                    },
                },
            )
            emit(
                "content_block_delta",
                {
                    "type": "content_block_delta",
                    "index": 0,
                    "delta": {
                        "type": "input_json_delta",
                        "partial_json": json.dumps(
                            plan["tool_input"], ensure_ascii=False
                        ),
                    },
                },
            )
            emit("content_block_stop", {"type": "content_block_stop", "index": 0})
            stop_reason = "tool_use"
        else:
            emit(
                "content_block_start",
                {
                    "type": "content_block_start",
                    "index": 0,
                    "content_block": {"type": "text", "text": ""},
                },
            )
            emit(
                "content_block_delta",
                {
                    "type": "content_block_delta",
                    "index": 0,
                    "delta": {"type": "text_delta", "text": plan["text"]},
                },
            )
            emit("content_block_stop", {"type": "content_block_stop", "index": 0})
            stop_reason = "end_turn"

        emit(
            "message_delta",
            {
                "type": "message_delta",
                "delta": {"stop_reason": stop_reason, "stop_sequence": None},
                "usage": {"output_tokens": plan["output_tokens"]},
            },
        )
        emit("message_stop", {"type": "message_stop"})
        return "".join(chunks)


__all__ = [
    "AnthropicSseMockServer",
    "ObservedToolResult",
    "assert_claude_mock_only_env",
    "build_claude_mock_env",
]
