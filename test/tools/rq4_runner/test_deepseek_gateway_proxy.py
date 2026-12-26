"""Offline unit + loopback integration tests for the shared DeepSeek gateway proxy.

All tests spin up a fake DeepSeek upstream on ``127.0.0.1:0`` and never touch
the external network.
"""

from __future__ import annotations

import base64
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import hashlib
import importlib.util
import json
import sys
import threading
import time
from pathlib import Path
from typing import Any
import urllib.error
import urllib.request
from urllib.parse import urlsplit

import pytest

ROOT = Path(__file__).resolve().parents[3]
MODULE_PATH = ROOT / "tools" / "rq4-runner" / "deepseek_gateway_proxy.py"


def _load_module():
    spec = importlib.util.spec_from_file_location(
        "rq4_deepseek_gateway_proxy", MODULE_PATH
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["rq4_deepseek_gateway_proxy"] = mod
    spec.loader.exec_module(mod)
    return mod


_MOD = _load_module()
start_deepseek_gateway = _MOD.start_deepseek_gateway
normalize_deepseek_model = _MOD.normalize_deepseek_model
translate_responses_request_to_chat = _MOD.translate_responses_request_to_chat
ProviderBlockedError = _MOD.ProviderBlockedError
DeepSeekGatewayHandle = _MOD.DeepSeekGatewayHandle

_CLIENT_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


# ---------------------------------------------------------------------------
# Fake local DeepSeek upstream
# ---------------------------------------------------------------------------


class _FakeDeepSeekServer:
    def __init__(
        self,
        responder: Callable[[BaseHTTPRequestHandler, dict[str, Any]], None],
    ) -> None:
        self._responder = responder
        self._requests_lock = threading.Lock()
        self.requests: list[dict[str, Any]] = []
        parent = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length") or "0")
                raw = self.rfile.read(length) if length > 0 else b""
                try:
                    parsed = json.loads(raw.decode("utf-8")) if raw else None
                except (UnicodeDecodeError, json.JSONDecodeError):
                    parsed = None
                record = {
                    "path": urlsplit(self.path).path,
                    "headers": {
                        str(key).lower(): str(value)
                        for key, value in self.headers.items()
                    },
                    "raw_body": raw,
                    "body": parsed,
                }
                with parent._requests_lock:
                    parent.requests.append(record)
                parent._responder(self, record)

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._server.daemon_threads = True
        self._thread = threading.Thread(
            target=self._server.serve_forever,
            kwargs={"poll_interval": 0.05},
            daemon=True,
        )
        self._thread.start()

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self._server.server_address[1]}"

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=5.0)

    def __enter__(self) -> "_FakeDeepSeekServer":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


def _write_raw_response(
    handler: BaseHTTPRequestHandler,
    *,
    status: int,
    content_type: str,
    body: bytes,
) -> None:
    handler.send_response(status)
    handler.send_header("Content-Type", content_type)
    handler.send_header("Content-Length", str(len(body)))
    handler.send_header("Connection", "close")
    handler.end_headers()
    if body:
        handler.wfile.write(body)
        handler.wfile.flush()
    handler.close_connection = True


def _respond_json(status: int, payload: Any) -> Callable[..., None]:
    body = json.dumps(payload).encode("utf-8")

    def responder(handler: BaseHTTPRequestHandler, record: dict[str, Any]) -> None:
        _write_raw_response(
            handler, status=status, content_type="application/json", body=body
        )

    return responder


def _respond_sse_bytes(
    body: bytes, *, status: int = 200, content_type: str = "text/event-stream"
) -> Callable[..., None]:
    def responder(handler: BaseHTTPRequestHandler, record: dict[str, Any]) -> None:
        _write_raw_response(
            handler, status=status, content_type=content_type, body=body
        )

    return responder


def _respond_sse_events(events: list[str], *, status: int = 200) -> Callable[..., None]:
    return _respond_sse_bytes("".join(events).encode("utf-8"), status=status)


# ---------------------------------------------------------------------------
# Client + log helpers
# ---------------------------------------------------------------------------


def _post_json(
    url: str,
    payload: Any,
    *,
    headers: dict[str, str] | None = None,
    timeout: float = 15.0,
) -> tuple[int, dict[str, str], bytes]:
    body = json.dumps(payload).encode("utf-8")
    request_headers = {"Content-Type": "application/json"}
    if headers:
        request_headers.update(headers)
    req = urllib.request.Request(
        url, data=body, headers=request_headers, method="POST"
    )
    try:
        with _CLIENT_OPENER.open(req, timeout=timeout) as resp:
            return (
                int(resp.status),
                {str(k).lower(): str(v) for k, v in resp.headers.items()},
                resp.read(),
            )
    except urllib.error.HTTPError as exc:
        error_body = exc.read()
        error_headers = (
            {str(k).lower(): str(v) for k, v in exc.headers.items()}
            if exc.headers is not None
            else {}
        )
        return int(exc.code), error_headers, error_body


def _get_json(url: str, *, timeout: float = 5.0) -> tuple[int, Any]:
    req = urllib.request.Request(url, method="GET")
    with _CLIENT_OPENER.open(req, timeout=timeout) as resp:
        return int(resp.status), json.loads(resp.read().decode("utf-8"))


def _read_rows(log_path: Path) -> list[dict[str, Any]]:
    text = log_path.read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def _parse_sse(raw: bytes) -> list[tuple[str | None, str]]:
    events: list[tuple[str | None, str]] = []
    current_event: str | None = None
    data_lines: list[str] = []

    def flush() -> None:
        nonlocal current_event, data_lines
        if data_lines:
            events.append((current_event, "\n".join(data_lines)))
            data_lines = []
        current_event = None

    for line in raw.decode("utf-8").splitlines():
        if line == "":
            flush()
            continue
        if line.startswith(":"):
            continue
        field, sep, value = line.partition(":")
        if not sep:
            continue
        if value.startswith(" "):
            value = value[1:]
        if field == "event":
            current_event = value.strip()
        elif field == "data":
            data_lines.append(value)
    flush()
    return events


def _start_gateway(
    tmp_path: Path,
    upstream_base_url: str,
    *,
    api_key: str = "test-deepseek-key",
    usage_role: str = "main_agent",
    on_anthropic_tool_result_observed: Callable[[str], None] | None = None,
    allowed_models: frozenset[str] | None = None,
    on_upstream_evidence: Callable[[dict[str, Any]], None] | None = None,
) -> tuple[DeepSeekGatewayHandle, Path]:
    log_path = tmp_path / "proxy_physical_requests.jsonl"
    handle = start_deepseek_gateway(
        api_key=api_key,
        log_path=log_path,
        upstream_base_url=upstream_base_url,
        usage_role=usage_role,
        on_anthropic_tool_result_observed=on_anthropic_tool_result_observed,
        allowed_models=allowed_models,
        on_upstream_evidence=on_upstream_evidence,
    )
    return handle, log_path


# ---------------------------------------------------------------------------
# 1. Startup validation + model normalization
# ---------------------------------------------------------------------------


def test_startup_rejects_non_deepseek_upstream_hosts(tmp_path: Path) -> None:
    log_path = tmp_path / "rejected.jsonl"
    for bad_url in (
        "https://api.openai.com",
        "https://api.anthropic.com",
        "https://chatgpt.com/backend-api",
        "http://api.deepseek.com",
        "https://api.deepseek.com/v1?x=1",
        "ftp://api.deepseek.com",
    ):
        with pytest.raises(ValueError):
            start_deepseek_gateway(
                api_key="test-key",
                log_path=log_path,
                upstream_base_url=bad_url,
            )
    assert not log_path.exists()
    assert _MOD.ALLOWED_UPSTREAM_HOSTS == frozenset(
        {"api.deepseek.com", "127.0.0.1", "localhost"}
    )


def test_normalize_deepseek_model() -> None:
    assert normalize_deepseek_model("deepseek-flash[1m]") == "deepseek-flash"
    assert normalize_deepseek_model("deepseek/deepseek-chat[1m]") == "deepseek-chat"
    assert (
        normalize_deepseek_model("deepseek-official/deepseek-reasoner")
        == "deepseek-reasoner"
    )
    assert normalize_deepseek_model("  deepseek-flash  ") == "deepseek-flash"
    for blocked in (
        "claude-sonnet-4-5",
        "anthropic/claude-opus",
        "gpt-5.4",
        "gpt-4o",
        "o1-mini",
        "o3",
        "o4-mini",
        "gemini-2.5-pro",
        "deepseek/gpt-4o",
        "qwen3-coder",
        "",
    ):
        with pytest.raises(ProviderBlockedError):
            normalize_deepseek_model(blocked)


def test_normalize_deepseek_model_enforces_frozen_allowlist() -> None:
    assert _MOD.ALLOWED_DEEPSEEK_MODELS == frozenset(
        {"deepseek-chat", "deepseek-reasoner", "deepseek-flash", "deepseek-coder"}
    )
    for model in sorted(_MOD.ALLOWED_DEEPSEEK_MODELS):
        assert normalize_deepseek_model(model) == model
        assert normalize_deepseek_model(f"deepseek/{model}[1m]") == model
        assert normalize_deepseek_model(model.upper()) == model
    for blocked in (
        "deepseek-unknown-999",
        "deepseek-v3",
        "deepseek-chat-preview",
        "deepseek-official/deepseek-unknown-999[1m]",
    ):
        with pytest.raises(ProviderBlockedError):
            normalize_deepseek_model(blocked)
    pinned = frozenset({"deepseek-flash"})
    assert (
        normalize_deepseek_model("deepseek-flash[1m]", allowed_models=pinned)
        == "deepseek-flash"
    )
    with pytest.raises(ProviderBlockedError):
        normalize_deepseek_model("deepseek-chat", allowed_models=pinned)
    with pytest.raises(ProviderBlockedError):
        translate_responses_request_to_chat(
            {"model": "deepseek-chat", "input": "hi"}, allowed_models=pinned
        )


def test_gateway_pinned_allowed_models_blocks_other_deepseek_models(
    tmp_path: Path,
) -> None:
    with _FakeDeepSeekServer(_respond_json(200, {"ok": True})) as upstream:
        handle, log_path = _start_gateway(
            tmp_path,
            upstream.base_url,
            allowed_models=frozenset({"deepseek-flash"}),
        )
        try:
            route_payloads = [
                (
                    f"{handle.anthropic_base_url}/v1/messages",
                    {
                        "model": "deepseek-chat",
                        "max_tokens": 16,
                        "messages": [{"role": "user", "content": "hi"}],
                    },
                ),
                (
                    f"{handle.anthropic_base_url}/v1/messages/count_tokens",
                    {
                        "model": "deepseek-chat",
                        "messages": [{"role": "user", "content": "hi"}],
                    },
                ),
                (
                    f"{handle.openai_base_url}/chat/completions",
                    {
                        "model": "deepseek-reasoner",
                        "messages": [{"role": "user", "content": "hi"}],
                    },
                ),
                (
                    f"{handle.openai_base_url}/responses",
                    {"model": "deepseek-chat", "input": "hi"},
                ),
            ]
            for url, payload in route_payloads:
                status, _, body = _post_json(url, payload)
                assert status == 403, (url, body)
                parsed = json.loads(body.decode("utf-8"))
                assert "error" in parsed
            assert upstream.requests == []
            terminal_rows = [
                row for row in _read_rows(log_path) if row["revision"] == 1
            ]
            assert len(terminal_rows) == len(route_payloads)
            for row in terminal_rows:
                assert row["status"] == "blocked_provider"
                assert row["http_status"] == 403
                assert row["billing_available"] is False
            # The pinned model still passes validation and reaches upstream.
            status, _, _ = _post_json(
                f"{handle.openai_base_url}/chat/completions",
                {
                    "model": "deepseek-flash[1m]",
                    "messages": [{"role": "user", "content": "hi"}],
                },
            )
            assert status == 200
            assert upstream.requests[0]["body"]["model"] == "deepseek-flash"
        finally:
            handle.close()


def test_allowed_host_redirect_handler_revalidates_full_url() -> None:
    handler = _MOD._AllowedHostRedirectHandler(allow_loopback=False)
    req = urllib.request.Request(
        "https://api.deepseek.com/v1/chat/completions",
        headers={"Authorization": "Bearer test"},
        method="GET",
    )
    blocked_targets = [
        "http://api.deepseek.com/v1/chat/completions",
        "http://127.0.0.1:8080/v1/chat/completions",
        "https://127.0.0.1:8080/v1/chat/completions",
        "https://localhost:8080/v1/chat/completions",
        "https://user:pass@api.deepseek.com/v1/chat/completions",
        "https://api.openai.com/v1/chat/completions",
        "//127.0.0.1:8080/v1/chat/completions",
        "ftp://api.deepseek.com/v1/chat/completions",
    ]
    for target in blocked_targets:
        with pytest.raises(urllib.error.URLError, match="blocked redirect"):
            handler.redirect_request(req, None, 302, "Found", {}, target)

    redirected = handler.redirect_request(
        req,
        None,
        302,
        "Found",
        {},
        "https://api.deepseek.com/v1/chat/completions",
    )
    assert redirected.full_url == "https://api.deepseek.com/v1/chat/completions"
    relative = handler.redirect_request(
        req, None, 302, "Found", {}, "/v1/chat/completions"
    )
    assert relative.full_url == "https://api.deepseek.com/v1/chat/completions"

    loopback_handler = _MOD._AllowedHostRedirectHandler(allow_loopback=True)
    loopback_req = urllib.request.Request(
        "http://127.0.0.1:9000/v1/chat/completions", method="GET"
    )
    loopback_redirect = loopback_handler.redirect_request(
        loopback_req,
        None,
        302,
        "Found",
        {},
        "http://127.0.0.1:8080/v1/chat/completions",
    )
    assert loopback_redirect.full_url == "http://127.0.0.1:8080/v1/chat/completions"
    for target in (
        "http://api.deepseek.com/v1/chat/completions",
        "https://api.openai.com/v1/chat/completions",
    ):
        with pytest.raises(urllib.error.URLError, match="blocked redirect"):
            loopback_handler.redirect_request(loopback_req, None, 302, "Found", {}, target)


def test_bypasses_system_proxy_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:1")
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:1")
    monkeypatch.setenv("ALL_PROXY", "http://127.0.0.1:1")

    payload = {
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "model": "deepseek-chat",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "ok"},
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": 10,
            "completion_tokens": 2,
            "total_tokens": 12,
            "prompt_cache_hit_tokens": 4,
            "prompt_cache_miss_tokens": 6,
        },
    }
    with _FakeDeepSeekServer(_respond_json(200, payload)) as upstream:
        handle, _ = _start_gateway(tmp_path, upstream.base_url)
        try:
            status, _, body = _post_json(
                f"{handle.openai_base_url}/chat/completions",
                {
                    "model": "deepseek-chat",
                    "messages": [{"role": "user", "content": "hi"}],
                },
            )
            assert status == 200
            assert json.loads(body.decode("utf-8"))["choices"][0]["message"][
                "content"
            ] == "ok"
            assert len(upstream.requests) == 1
        finally:
            handle.close()


# ---------------------------------------------------------------------------
# 2. Blocked non-DeepSeek models across all three routes
# ---------------------------------------------------------------------------


def test_non_deepseek_models_rejected_403_all_routes(tmp_path: Path) -> None:
    def responder(handler: BaseHTTPRequestHandler, record: dict[str, Any]) -> None:
        _write_raw_response(
            handler,
            status=500,
            content_type="application/json",
            body=b'{"error": "should not be called"}',
        )

    with _FakeDeepSeekServer(responder) as upstream:
        handle, log_path = _start_gateway(tmp_path, upstream.base_url)
        try:
            route_payloads = [
                (
                    "anthropic",
                    f"{handle.anthropic_base_url}/v1/messages",
                    {
                        "model": None,
                        "max_tokens": 16,
                        "messages": [{"role": "user", "content": "hi"}],
                    },
                ),
                (
                    "chat",
                    f"{handle.openai_base_url}/chat/completions",
                    {"model": None, "messages": [{"role": "user", "content": "hi"}]},
                ),
                (
                    "responses",
                    f"{handle.openai_base_url}/responses",
                    {"model": None, "input": "hi"},
                ),
            ]
            blocked_models = [
                "claude-sonnet-4-5",
                "gpt-5.4",
                "o3",
                "gemini-2.5-pro",
            ]
            for model in blocked_models:
                for _, url, template in route_payloads:
                    payload = dict(template)
                    payload["model"] = model
                    status, _, body = _post_json(url, payload)
                    assert status == 403, (model, url, body)
                    parsed = json.loads(body.decode("utf-8"))
                    assert "error" in parsed
            assert upstream.requests == []
            rows = _read_rows(log_path)
            assert len(rows) == len(blocked_models) * len(route_payloads)
            for row in rows:
                assert row["revision"] == 1
                assert row["lifecycle"] == "terminal"
                assert row["status"] == "blocked_provider"
                assert row["http_status"] == 403
                assert row["billing_available"] is False
                assert row["cache_miss_tokens"] is None
                assert row["cache_read_tokens"] is None
                assert row["completion_tokens"] is None
                assert row["prompt_tokens"] is None
                assert row["total_tokens"] is None
            assert {row["host_protocol"] for row in rows} == {
                "anthropic_messages",
                "openai_chat",
                "openai_responses",
            }
        finally:
            handle.close()


# ---------------------------------------------------------------------------
# 3. Route A: Anthropic Messages (streaming + non-streaming + count_tokens)
# ---------------------------------------------------------------------------


def test_route_a_anthropic_streaming_passthrough_and_logging(tmp_path: Path) -> None:
    sse_events = [
        'event: message_start\n'
        'data: {"type":"message_start","message":{"id":"msg_1","type":"message",'
        '"role":"assistant","model":"deepseek-flash","content":[],'
        '"usage":{"input_tokens":100,"cache_read_input_tokens":40,'
        '"cache_creation_input_tokens":5,"output_tokens":1}}}\n\n',
        'event: content_block_start\n'
        'data: {"type":"content_block_start","index":0,'
        '"content_block":{"type":"text","text":""}}\n\n',
        'event: content_block_delta\n'
        'data: {"type":"content_block_delta","index":0,'
        '"delta":{"type":"text_delta","text":"Let me read it."}}\n\n',
        'event: content_block_stop\n'
        'data: {"type":"content_block_stop","index":0}\n\n',
        'event: content_block_start\n'
        'data: {"type":"content_block_start","index":1,'
        '"content_block":{"type":"tool_use","id":"toolu_1","name":"Read","input":{}}}\n\n',
        'event: content_block_delta\n'
        'data: {"type":"content_block_delta","index":1,'
        '"delta":{"type":"input_json_delta","partial_json":"{\\"file_path\\":\\"a.txt\\"}"}}\n\n',
        'event: content_block_stop\n'
        'data: {"type":"content_block_stop","index":1}\n\n',
        'event: message_delta\n'
        'data: {"type":"message_delta","delta":{"stop_reason":"tool_use"},'
        '"usage":{"output_tokens":20}}\n\n',
        'event: message_stop\n'
        'data: {"type":"message_stop"}\n\n',
    ]
    upstream_sse = "".join(sse_events).encode("utf-8")

    with _FakeDeepSeekServer(_respond_sse_bytes(upstream_sse)) as upstream:
        handle, log_path = _start_gateway(tmp_path, upstream.base_url)
        try:
            payload = {
                "model": "deepseek-flash[1m]",
                "max_tokens": 128,
                "stream": True,
                "system": "sys prompt",
                "messages": [{"role": "user", "content": "read a.txt"}],
                "tools": [
                    {
                        "name": "Read",
                        "description": "read file",
                        "input_schema": {"type": "object", "properties": {}},
                    }
                ],
            }
            status, headers, body = _post_json(
                f"{handle.anthropic_base_url}/v1/messages",
                payload,
                headers={
                    "x-api-key": "client-dummy-key",
                    "anthropic-version": "2024-01-01",
                },
            )
            assert status == 200
            assert headers["content-type"].startswith("text/event-stream")
            # Strict read-only observation: exact SSE bytes pass through.
            assert body == upstream_sse

            upstream_req = upstream.requests[0]
            assert upstream_req["path"] == "/anthropic/v1/messages"
            assert upstream_req["headers"]["x-api-key"] == "test-deepseek-key"
            assert (
                upstream_req["headers"]["authorization"]
                == "Bearer test-deepseek-key"
            )
            assert upstream_req["headers"]["anthropic-version"] == "2024-01-01"
            forwarded = upstream_req["body"]
            assert forwarded["model"] == "deepseek-flash"
            assert forwarded["messages"] == payload["messages"]
            assert forwarded["system"] == payload["system"]
            assert forwarded["tools"] == payload["tools"]

            rows = _read_rows(log_path)
            assert [row["revision"] for row in rows] == [0, 1]
            pending, terminal = rows
            assert pending["lifecycle"] == "pending"
            assert pending["status"] == "pending"
            assert pending["host_protocol"] == "anthropic_messages"
            assert pending["configured_model_id"] == "deepseek-flash[1m]"
            assert pending["model_id"] == "deepseek-flash"
            assert pending["usage_role"] == "main_agent"
            assert pending["upstream_url"] == (
                f"{upstream.base_url}/anthropic/v1/messages"
            )
            assert pending["attempt_id"] == terminal["attempt_id"]
            assert terminal["lifecycle"] == "terminal"
            assert terminal["status"] == "completed"
            assert terminal["http_status"] == 200
            assert terminal["resolved_model_id"] == "deepseek-flash"
            assert terminal["billing_available"] is True
            assert terminal["input_includes_cache"] is False
            assert terminal["cache_miss_tokens"] == 100
            assert terminal["cache_read_tokens"] == 40
            assert terminal["cache_write_tokens"] == 5
            assert terminal["completion_tokens"] == 20
            assert terminal["prompt_tokens"] == 140
            assert terminal["total_tokens"] == 160
            assert terminal["error_message"] is None
            assert terminal["raw_usage"]["input_tokens"] == 100
            assert terminal["raw_usage"]["output_tokens"] == 20
            assert isinstance(terminal["latency_ms"], (int, float))
            assert terminal["finished_at_utc"]
        finally:
            handle.close()


def test_route_a_anthropic_non_streaming_and_root_alias(tmp_path: Path) -> None:
    upstream_payload = {
        "id": "msg_2",
        "type": "message",
        "role": "assistant",
        "model": "deepseek-chat",
        "content": [{"type": "text", "text": "hello"}],
        "stop_reason": "end_turn",
        "usage": {"input_tokens": 10, "output_tokens": 5},
    }
    upstream_body = json.dumps(upstream_payload).encode("utf-8")

    with _FakeDeepSeekServer(
        _respond_sse_bytes(upstream_body, content_type="application/json")
    ) as upstream:
        handle, log_path = _start_gateway(tmp_path, upstream.base_url)
        try:
            payload = {
                "model": "deepseek/deepseek-chat[1m]",
                "max_tokens": 64,
                "stream": False,
                "messages": [{"role": "user", "content": "hi"}],
            }
            status, _, body = _post_json(
                f"{handle.base_url}/v1/messages",
                payload,
                headers={"anthropic-version": "2023-06-01"},
            )
            assert status == 200
            assert body == upstream_body
            assert upstream.requests[0]["body"]["model"] == "deepseek-chat"
            assert upstream.requests[0]["path"] == "/anthropic/v1/messages"

            rows = _read_rows(log_path)
            assert len(rows) == 2
            terminal = rows[1]
            assert terminal["status"] == "completed"
            assert terminal["configured_model_id"] == "deepseek/deepseek-chat[1m]"
            assert terminal["model_id"] == "deepseek-chat"
            assert terminal["resolved_model_id"] == "deepseek-chat"
            assert terminal["billing_available"] is True
            assert terminal["input_includes_cache"] is False
            assert terminal["cache_miss_tokens"] == 10
            assert terminal["cache_read_tokens"] == 0
            assert terminal["cache_write_tokens"] == 0
            assert terminal["completion_tokens"] == 5
            assert terminal["prompt_tokens"] == 10
            assert terminal["total_tokens"] == 15
        finally:
            handle.close()


def test_route_a_count_tokens_forwarded_without_billing_row(tmp_path: Path) -> None:
    with _FakeDeepSeekServer(_respond_json(200, {"input_tokens": 42})) as upstream:
        handle, log_path = _start_gateway(tmp_path, upstream.base_url)
        try:
            payload = {
                "model": "deepseek/deepseek-flash[1m]",
                "messages": [{"role": "user", "content": "count me"}],
            }
            status, _, body = _post_json(
                f"{handle.anthropic_base_url}/v1/messages/count_tokens", payload
            )
            assert status == 200
            assert json.loads(body.decode("utf-8")) == {"input_tokens": 42}
            assert upstream.requests[0]["path"] == "/anthropic/v1/messages/count_tokens"
            assert upstream.requests[0]["body"]["model"] == "deepseek-flash"
            assert upstream.requests[0]["headers"]["anthropic-version"] == "2023-06-01"
            assert _read_rows(log_path) == []
        finally:
            handle.close()


def test_route_a_anthropic_tool_result_observer_read_only(tmp_path: Path) -> None:
    upstream_payload = {
        "id": "msg_obs",
        "type": "message",
        "role": "assistant",
        "model": "deepseek-flash",
        "content": [{"type": "text", "text": "ok"}],
        "stop_reason": "end_turn",
        "usage": {"input_tokens": 12, "output_tokens": 3},
    }
    upstream_body = json.dumps(upstream_payload).encode("utf-8")
    observed: list[str] = []

    with _FakeDeepSeekServer(
        _respond_sse_bytes(upstream_body, content_type="application/json")
    ) as upstream:
        handle, _ = _start_gateway(
            tmp_path,
            upstream.base_url,
            on_anthropic_tool_result_observed=observed.append,
        )
        try:
            payload = {
                "model": "deepseek-flash[1m]",
                "max_tokens": 64,
                "stream": False,
                "messages": [
                    {"role": "user", "content": "read a.txt"},
                    {
                        "role": "assistant",
                        "content": [
                            {
                                "type": "tool_use",
                                "id": "toolu_123",
                                "name": "Read",
                                "input": {"file_path": "a.txt"},
                            }
                        ],
                    },
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "tool_result",
                                "tool_use_id": "toolu_123",
                                "content": "file contents",
                            },
                            {"type": "text", "text": "continue"},
                        ],
                    },
                ],
            }
            status, _, body = _post_json(
                f"{handle.anthropic_base_url}/v1/messages", payload
            )
            assert status == 200
            assert body == upstream_body
            assert observed == ["toolu_123"]

            upstream_req = upstream.requests[0]
            forwarded = upstream_req["body"]
            expected = dict(payload)
            expected["model"] = "deepseek-flash"
            assert forwarded == expected
            assert forwarded["messages"] == payload["messages"]
            assert json.loads(upstream_req["raw_body"].decode("utf-8")) == expected
        finally:
            handle.close()


def test_route_a_anthropic_observer_none_v0_mode(tmp_path: Path) -> None:
    upstream_payload = {
        "id": "msg_v0",
        "type": "message",
        "role": "assistant",
        "model": "deepseek-chat",
        "content": [{"type": "text", "text": "ok"}],
        "stop_reason": "end_turn",
        "usage": {"input_tokens": 8, "output_tokens": 2},
    }
    upstream_body = json.dumps(upstream_payload).encode("utf-8")

    with _FakeDeepSeekServer(
        _respond_sse_bytes(upstream_body, content_type="application/json")
    ) as upstream:
        handle, log_path = _start_gateway(tmp_path, upstream.base_url)
        try:
            payload = {
                "model": "deepseek-chat",
                "max_tokens": 32,
                "stream": False,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "tool_result",
                                "tool_use_id": "toolu_123",
                                "content": "file contents",
                            }
                        ],
                    }
                ],
            }
            status, _, body = _post_json(
                f"{handle.anthropic_base_url}/v1/messages", payload
            )
            assert status == 200
            assert body == upstream_body
            assert upstream.requests[0]["body"]["messages"] == payload["messages"]
            terminal = _read_rows(log_path)[1]
            assert terminal["status"] == "completed"
        finally:
            handle.close()


def test_route_a_anthropic_observer_exception_never_breaks_proxy(
    tmp_path: Path,
) -> None:
    upstream_payload = {
        "id": "msg_err",
        "type": "message",
        "role": "assistant",
        "model": "deepseek-flash",
        "content": [{"type": "text", "text": "still ok"}],
        "stop_reason": "end_turn",
        "usage": {"input_tokens": 9, "output_tokens": 4},
    }
    upstream_body = json.dumps(upstream_payload).encode("utf-8")
    observed: list[str] = []

    def flaky_observer(tool_use_id: str) -> None:
        observed.append(tool_use_id)
        raise RuntimeError("observer boom")

    with _FakeDeepSeekServer(
        _respond_sse_bytes(upstream_body, content_type="application/json")
    ) as upstream:
        handle, log_path = _start_gateway(
            tmp_path,
            upstream.base_url,
            on_anthropic_tool_result_observed=flaky_observer,
        )
        try:
            payload = {
                "model": "deepseek-flash",
                "max_tokens": 32,
                "stream": False,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "tool_result",
                                "tool_use_id": "toolu_123",
                                "content": "a",
                            },
                            {
                                "type": "tool_result",
                                "tool_use_id": "toolu_456",
                                "content": "b",
                            },
                        ],
                    }
                ],
            }
            status, _, body = _post_json(
                f"{handle.anthropic_base_url}/v1/messages", payload
            )
            assert status == 200
            assert body == upstream_body
            assert observed == ["toolu_123", "toolu_456"]
            assert upstream.requests[0]["body"]["messages"] == payload["messages"]
            terminal = _read_rows(log_path)[1]
            assert terminal["status"] == "completed"
        finally:
            handle.close()


# ---------------------------------------------------------------------------
# 4. Route B: OpenAI Chat Completions
# ---------------------------------------------------------------------------


def test_route_b_chat_streaming_injects_stream_options_and_usage(tmp_path: Path) -> None:
    events = [
        'data: {"id":"chatcmpl-1","object":"chat.completion.chunk","created":1,'
        '"model":"deepseek-chat","choices":[{"index":0,'
        '"delta":{"role":"assistant","content":"Hel"},"finish_reason":null}]}\n\n',
        'data: {"id":"chatcmpl-1","object":"chat.completion.chunk","created":1,'
        '"model":"deepseek-chat","choices":[{"index":0,'
        '"delta":{"content":"lo"},"finish_reason":"stop"}]}\n\n',
        'data: {"id":"chatcmpl-1","object":"chat.completion.chunk","created":1,'
        '"model":"deepseek-chat","choices":[],"usage":{"prompt_tokens":120,'
        '"completion_tokens":30,"total_tokens":150,'
        '"prompt_cache_hit_tokens":70,"prompt_cache_miss_tokens":50,'
        '"completion_tokens_details":{"reasoning_tokens":4}}}\n\n',
        "data: [DONE]\n\n",
    ]
    upstream_sse = "".join(events).encode("utf-8")

    with _FakeDeepSeekServer(_respond_sse_bytes(upstream_sse)) as upstream:
        handle, log_path = _start_gateway(tmp_path, upstream.base_url)
        try:
            payload = {
                "model": "deepseek-official/deepseek-chat[1m]",
                "stream": True,
                "messages": [{"role": "user", "content": "hi"}],
            }
            status, headers, body = _post_json(
                f"{handle.openai_base_url}/chat/completions",
                payload,
                headers={"Authorization": "Bearer dummy-client-key"},
            )
            assert status == 200
            assert headers["content-type"].startswith("text/event-stream")
            assert body == upstream_sse

            upstream_req = upstream.requests[0]
            assert upstream_req["path"] == "/v1/chat/completions"
            assert upstream_req["headers"]["authorization"] == "Bearer test-deepseek-key"
            forwarded = upstream_req["body"]
            assert forwarded["model"] == "deepseek-chat"
            assert forwarded["stream"] is True
            assert forwarded["stream_options"] == {"include_usage": True}
            assert forwarded["messages"] == payload["messages"]

            rows = _read_rows(log_path)
            assert len(rows) == 2
            pending, terminal = rows
            assert pending["status"] == "pending"
            assert pending["host_protocol"] == "openai_chat"
            assert pending["configured_model_id"] == "deepseek-official/deepseek-chat[1m]"
            assert pending["model_id"] == "deepseek-chat"
            assert pending["upstream_url"] == f"{upstream.base_url}/v1/chat/completions"
            assert terminal["status"] == "completed"
            assert terminal["resolved_model_id"] == "deepseek-chat"
            assert terminal["billing_available"] is True
            assert terminal["input_includes_cache"] is True
            assert terminal["cache_miss_tokens"] == 50
            assert terminal["cache_read_tokens"] == 70
            assert terminal["cache_write_tokens"] == 0
            assert terminal["completion_tokens"] == 30
            assert terminal["prompt_tokens"] == 120
            assert terminal["total_tokens"] == 150
            assert terminal["reasoning_tokens"] == 4
            assert terminal["raw_usage"]["prompt_cache_hit_tokens"] == 70
        finally:
            handle.close()


def test_route_b_chat_non_streaming_usage_fallback(tmp_path: Path) -> None:
    payload = {
        "id": "chatcmpl-2",
        "object": "chat.completion",
        "model": "deepseek-chat",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "hi"},
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": 100,
            "completion_tokens": 20,
            "total_tokens": 120,
            "prompt_tokens_details": {"cached_tokens": 30},
        },
    }
    with _FakeDeepSeekServer(_respond_json(200, payload)) as upstream:
        handle, log_path = _start_gateway(tmp_path, upstream.base_url)
        try:
            status, _, body = _post_json(
                f"{handle.openai_base_url}/chat/completions",
                {
                    "model": "deepseek-chat",
                    "messages": [{"role": "user", "content": "hi"}],
                },
            )
            assert status == 200
            assert json.loads(body.decode("utf-8")) == payload
            assert "stream_options" not in upstream.requests[0]["body"]
            terminal = _read_rows(log_path)[1]
            assert terminal["billing_available"] is True
            assert terminal["input_includes_cache"] is True
            assert terminal["cache_read_tokens"] == 30
            assert terminal["cache_miss_tokens"] == 70
            assert terminal["cache_write_tokens"] == 0
            assert terminal["prompt_tokens"] == 100
            assert terminal["total_tokens"] == 120
            assert terminal["reasoning_tokens"] is None
        finally:
            handle.close()


def test_missing_upstream_usage_never_zero_fills(tmp_path: Path) -> None:
    events = [
        'data: {"id":"chatcmpl-3","object":"chat.completion.chunk","created":1,'
        '"model":"deepseek-chat","choices":[{"index":0,'
        '"delta":{"role":"assistant","content":"hi"},"finish_reason":"stop"}]}\n\n',
        "data: [DONE]\n\n",
    ]
    with _FakeDeepSeekServer(_respond_sse_events(events)) as upstream:
        handle, log_path = _start_gateway(tmp_path, upstream.base_url)
        try:
            status, _, _ = _post_json(
                f"{handle.openai_base_url}/chat/completions",
                {
                    "model": "deepseek-chat",
                    "stream": True,
                    "messages": [{"role": "user", "content": "hi"}],
                },
            )
            assert status == 200
            rows = _read_rows(log_path)
            assert len(rows) == 2
            terminal = rows[1]
            assert terminal["status"] == "completed"
            assert terminal["billing_available"] is False
            assert terminal["input_includes_cache"] is True
            for key in (
                "cache_miss_tokens",
                "cache_read_tokens",
                "cache_write_tokens",
                "completion_tokens",
                "prompt_tokens",
                "total_tokens",
                "reasoning_tokens",
            ):
                assert terminal[key] is None, key
            assert terminal["raw_usage"] is None
        finally:
            handle.close()


def test_route_a_streaming_missing_usage_never_zero_fills(tmp_path: Path) -> None:
    events = [
        'event: message_start\n'
        'data: {"type":"message_start","message":{"id":"msg_x","type":"message",'
        '"role":"assistant","model":"deepseek-flash","content":[]}}\n\n',
        'event: message_stop\n'
        'data: {"type":"message_stop"}\n\n',
    ]
    with _FakeDeepSeekServer(_respond_sse_events(events)) as upstream:
        handle, log_path = _start_gateway(tmp_path, upstream.base_url)
        try:
            status, _, _ = _post_json(
                f"{handle.anthropic_base_url}/v1/messages",
                {
                    "model": "deepseek-flash",
                    "max_tokens": 8,
                    "stream": True,
                    "messages": [{"role": "user", "content": "hi"}],
                },
            )
            assert status == 200
            terminal = _read_rows(log_path)[1]
            assert terminal["status"] == "completed"
            assert terminal["resolved_model_id"] == "deepseek-flash"
            assert terminal["billing_available"] is False
            assert terminal["input_includes_cache"] is False
            for key in (
                "cache_miss_tokens",
                "cache_read_tokens",
                "cache_write_tokens",
                "completion_tokens",
                "prompt_tokens",
                "total_tokens",
                "reasoning_tokens",
            ):
                assert terminal[key] is None, key
            assert terminal["raw_usage"] is None
        finally:
            handle.close()


def test_upstream_http_error_logged_as_error_and_passed_through(tmp_path: Path) -> None:
    error_body = json.dumps(
        {"error": {"message": "rate limited", "type": "rate_limit_error"}}
    ).encode("utf-8")
    with _FakeDeepSeekServer(
        _respond_sse_bytes(error_body, status=429, content_type="application/json")
    ) as upstream:
        handle, log_path = _start_gateway(tmp_path, upstream.base_url)
        try:
            status, _, body = _post_json(
                f"{handle.openai_base_url}/chat/completions",
                {
                    "model": "deepseek-chat",
                    "messages": [{"role": "user", "content": "hi"}],
                },
            )
            assert status == 429
            assert body == error_body
            rows = _read_rows(log_path)
            assert len(rows) == 2
            pending, terminal = rows
            assert pending["status"] == "pending"
            assert terminal["status"] == "error"
            assert terminal["http_status"] == 429
            assert terminal["billing_available"] is False
            assert terminal["cache_miss_tokens"] is None
            assert terminal["attempt_id"] == pending["attempt_id"]
            assert terminal["resolved_model_id"] is None
            assert "rate_limit_error" in terminal["error_message"]
            assert "rate limited" not in terminal["error_message"]
        finally:
            handle.close()


# ---------------------------------------------------------------------------
# 5. Route C: OpenAI Responses API translation + streaming
# ---------------------------------------------------------------------------


def test_translate_responses_request_to_chat_full_history() -> None:
    body = {
        "model": "deepseek/deepseek-flash[1m]",
        "instructions": "You are helpful.",
        "input": [
            {
                "type": "message",
                "role": "developer",
                "content": [{"type": "input_text", "text": "dev rule"}],
            },
            {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": "hello"}],
            },
            {
                "type": "message",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "thinking"}],
            },
            {
                "type": "reasoning",
                "id": "rs_1",
                "summary": [],
                "encrypted_content": "openai-secret",
            },
            {
                "type": "function_call",
                "call_id": "call_1",
                "name": "get_weather",
                "arguments": '{"city":"Tokyo"}',
            },
            {
                "type": "function_call",
                "call_id": "call_2",
                "name": "get_time",
                "arguments": "{}",
            },
            {
                "type": "function_call_output",
                "call_id": "call_1",
                "output": "sunny",
            },
            {
                "type": "function_call_output",
                "call_id": "call_2",
                "output": [{"type": "input_text", "text": "12:00"}],
            },
            {"type": "message", "role": "user", "content": "thanks"},
        ],
        "tools": [
            {
                "type": "function",
                "name": "get_weather",
                "description": "weather lookup",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                },
            },
            {"type": "web_search"},
            {"type": "namespace", "name": "ns", "tools": []},
            {"type": "file_search"},
            {
                "type": "custom",
                "name": "apply_patch",
                "description": "apply a patch",
            },
        ],
        "tool_choice": {"type": "function", "name": "get_weather"},
        "max_output_tokens": 256,
        "temperature": 0.2,
        "top_p": 0.9,
        "parallel_tool_calls": False,
        "stream": True,
    }
    chat = translate_responses_request_to_chat(body)
    assert chat["model"] == "deepseek-flash"
    assert chat["messages"] == [
        {"role": "system", "content": "You are helpful."},
        {"role": "system", "content": "dev rule"},
        {"role": "user", "content": "hello"},
        {
            "role": "assistant",
            "content": "thinking",
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "arguments": '{"city":"Tokyo"}',
                    },
                },
                {
                    "id": "call_2",
                    "type": "function",
                    "function": {"name": "get_time", "arguments": "{}"},
                },
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": "sunny"},
        {"role": "tool", "tool_call_id": "call_2", "content": "12:00"},
        {"role": "user", "content": "thanks"},
    ]
    assert chat["tools"] == [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "weather lookup",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "apply_patch",
                "description": "apply a patch",
                "parameters": {
                    "type": "object",
                    "properties": {"input": {"type": "string"}},
                    "required": ["input"],
                },
            },
        },
    ]
    assert chat["tool_choice"] == {
        "type": "function",
        "function": {"name": "get_weather"},
    }
    assert chat["max_tokens"] == 256
    assert chat["temperature"] == 0.2
    assert chat["top_p"] == 0.9
    assert chat["parallel_tool_calls"] is False
    assert chat["stream"] is True
    assert chat["stream_options"] == {"include_usage": True}
    serialized = json.dumps(chat)
    assert "openai-secret" not in serialized
    assert "web_search" not in serialized
    assert "namespace" not in serialized
    assert "file_search" not in serialized


def test_translate_responses_request_string_input_custom_tools_and_defaults() -> None:
    chat = translate_responses_request_to_chat(
        {
            "model": "deepseek-flash",
            "input": "hi",
            "stream": False,
            "tools": [{"type": "web_search"}],
            "tool_choice": "auto",
            "max_output_tokens": 0,
        }
    )
    assert chat == {
        "model": "deepseek-flash",
        "messages": [{"role": "user", "content": "hi"}],
        "stream": False,
    }
    assert "tools" not in chat
    assert "tool_choice" not in chat
    assert "stream_options" not in chat
    assert "max_tokens" not in chat

    custom = translate_responses_request_to_chat(
        {
            "model": "deepseek-flash",
            "input": [
                {
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "patching"}],
                },
                {
                    "type": "custom_tool_call",
                    "call_id": "call_c1",
                    "name": "apply_patch",
                    "input": "*** Begin Patch",
                },
                {
                    "type": "custom_tool_call_output",
                    "call_id": "call_c1",
                    "output": {"ok": True},
                },
            ],
            "tools": [
                {"type": "custom", "name": "apply_patch", "description": "patch"}
            ],
            "tool_choice": "required",
        }
    )
    assert custom["stream"] is True
    assert custom["stream_options"] == {"include_usage": True}
    assert custom["tool_choice"] == "required"
    assistant_msg = custom["messages"][0]
    assert assistant_msg["role"] == "assistant"
    assert assistant_msg["content"] == "patching"
    call = assistant_msg["tool_calls"][0]
    assert call["id"] == "call_c1"
    assert call["function"]["name"] == "apply_patch"
    assert json.loads(call["function"]["arguments"]) == {"input": "*** Begin Patch"}
    tool_msg = custom["messages"][1]
    assert tool_msg["role"] == "tool"
    assert tool_msg["tool_call_id"] == "call_c1"
    assert json.loads(tool_msg["content"]) == {"ok": True}


def test_translate_responses_interleaved_additional_context_after_tool_calls() -> None:
    chat = translate_responses_request_to_chat(
        {
            "model": "deepseek-flash",
            "input": [
                {
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": "inspect files"}],
                },
                {
                    "type": "function_call",
                    "call_id": "call_1",
                    "name": "read",
                    "arguments": '{"path":"a.txt"}',
                },
                {
                    "type": "message",
                    "role": "developer",
                    "content": [
                        {
                            "type": "input_text",
                            "text": "PostToolUse: additionalContext",
                        }
                    ],
                },
                {
                    "type": "function_call_output",
                    "call_id": "call_1",
                    "output": "file-a",
                },
                {
                    "type": "function_call",
                    "call_id": "call_2",
                    "name": "read",
                    "arguments": '{"path":"b.txt"}',
                },
                {
                    "type": "function_call",
                    "call_id": "call_3",
                    "name": "read",
                    "arguments": '{"path":"c.txt"}',
                },
                {
                    "type": "function_call_output",
                    "call_id": "call_2",
                    "output": "file-b",
                },
                {
                    "type": "message",
                    "role": "user",
                    "content": [
                        {"type": "input_text", "text": "PostToolUse: hook feedback"}
                    ],
                },
                {
                    "type": "function_call_output",
                    "call_id": "call_3",
                    "output": "file-c",
                },
            ],
        }
    )
    assert chat["messages"] == [
        {"role": "user", "content": "inspect files"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "read", "arguments": '{"path":"a.txt"}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": "file-a"},
        {"role": "system", "content": "PostToolUse: additionalContext"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_2",
                    "type": "function",
                    "function": {"name": "read", "arguments": '{"path":"b.txt"}'},
                },
                {
                    "id": "call_3",
                    "type": "function",
                    "function": {"name": "read", "arguments": '{"path":"c.txt"}'},
                },
            ],
        },
        {"role": "tool", "tool_call_id": "call_2", "content": "file-b"},
        {"role": "tool", "tool_call_id": "call_3", "content": "file-c"},
        {"role": "user", "content": "PostToolUse: hook feedback"},
    ]


def test_translate_responses_synthesizes_missing_tool_output() -> None:
    chat = translate_responses_request_to_chat(
        {
            "model": "deepseek-flash",
            "input": [
                {
                    "type": "function_call",
                    "call_id": "call_a",
                    "name": "read",
                    "arguments": "{}",
                },
                {
                    "type": "function_call",
                    "call_id": "call_b",
                    "name": "write",
                    "arguments": "{}",
                },
                {
                    "type": "function_call_output",
                    "call_id": "call_b",
                    "output": "ok",
                },
            ],
        }
    )
    assert chat["messages"] == [
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_a",
                    "type": "function",
                    "function": {"name": "read", "arguments": "{}"},
                },
                {
                    "id": "call_b",
                    "type": "function",
                    "function": {"name": "write", "arguments": "{}"},
                },
            ],
        },
        {"role": "tool", "tool_call_id": "call_a", "content": ""},
        {"role": "tool", "tool_call_id": "call_b", "content": "ok"},
    ]


def test_translate_responses_drops_orphaned_tool_output() -> None:
    chat = translate_responses_request_to_chat(
        {
            "model": "deepseek-flash",
            "input": [
                {
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": "start"}],
                },
                {
                    "type": "function_call_output",
                    "call_id": "call_orphan",
                    "output": "stray",
                },
                {
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": "continue"}],
                },
            ],
        }
    )
    assert chat["messages"] == [
        {"role": "user", "content": "start"},
        {"role": "user", "content": "continue"},
    ]


def test_normalize_tool_call_adjacency_reports_anomaly_stats() -> None:
    clean_stats: dict[str, int] = {}
    clean_messages = [
        {"role": "user", "content": "go"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "read", "arguments": "{}"},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": "ok"},
    ]
    normalized = _MOD._normalize_tool_call_adjacency(
        clean_messages, stats=clean_stats
    )
    assert normalized == clean_messages
    assert clean_stats == {
        "reordered_tool_results": 0,
        "synthesized_missing_tool_results": 0,
        "dropped_orphaned_tool_results": 0,
        "deduped_tool_results": 0,
    }

    messages = [
        {"role": "user", "content": "go"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "read", "arguments": "{}"},
                },
                {
                    "id": "call_2",
                    "type": "function",
                    "function": {"name": "read", "arguments": "{}"},
                },
                {
                    "id": "call_3",
                    "type": "function",
                    "function": {"name": "read", "arguments": "{}"},
                },
            ],
        },
        {"role": "system", "content": "interleaved hook"},
        {"role": "tool", "tool_call_id": "call_1", "content": "r1"},
        {"role": "user", "content": "note"},
        {"role": "tool", "tool_call_id": "call_2", "content": "r2"},
        {"role": "tool", "tool_call_id": "call_2", "content": "r2-dup"},
        {"role": "tool", "tool_call_id": "call_orphan", "content": "stray"},
    ]
    stats: dict[str, int] = {}
    normalized = _MOD._normalize_tool_call_adjacency(messages, stats=stats)
    assert normalized == [
        {"role": "user", "content": "go"},
        messages[1],
        {"role": "tool", "tool_call_id": "call_1", "content": "r1"},
        {"role": "tool", "tool_call_id": "call_2", "content": "r2"},
        {"role": "tool", "tool_call_id": "call_3", "content": ""},
        {"role": "system", "content": "interleaved hook"},
        {"role": "user", "content": "note"},
    ]
    assert stats == {
        "reordered_tool_results": 2,
        "synthesized_missing_tool_results": 1,
        "dropped_orphaned_tool_results": 1,
        "deduped_tool_results": 1,
    }


def test_translate_responses_request_to_chat_reports_stats() -> None:
    stats: dict[str, int] = {}
    chat = translate_responses_request_to_chat(
        {
            "model": "deepseek-flash",
            "input": [
                {
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": "go"}],
                },
                {
                    "type": "function_call",
                    "call_id": "call_1",
                    "name": "read",
                    "arguments": "{}",
                },
                {
                    "type": "message",
                    "role": "developer",
                    "content": [{"type": "input_text", "text": "hook"}],
                },
                {
                    "type": "function_call_output",
                    "call_id": "call_1",
                    "output": "r1",
                },
                {
                    "type": "function_call",
                    "call_id": "call_2",
                    "name": "read",
                    "arguments": "{}",
                },
                {
                    "type": "function_call_output",
                    "call_id": "call_2",
                    "output": "r2",
                },
                {
                    "type": "function_call_output",
                    "call_id": "call_2",
                    "output": "r2-dup",
                },
                {
                    "type": "function_call_output",
                    "call_id": "call_orphan",
                    "output": "stray",
                },
                {
                    "type": "function_call",
                    "call_id": "call_3",
                    "name": "read",
                    "arguments": "{}",
                },
            ],
        },
        stats_out=stats,
    )
    assert stats == {
        "reordered_tool_results": 1,
        "synthesized_missing_tool_results": 1,
        "dropped_orphaned_tool_results": 1,
        "deduped_tool_results": 1,
    }
    tool_ids = [
        message.get("tool_call_id")
        for message in chat["messages"]
        if message["role"] == "tool"
    ]
    assert tool_ids == ["call_1", "call_2", "call_3"]


def test_route_c_responses_streaming_text_end_to_end(tmp_path: Path) -> None:
    chat_events = [
        'data: {"id":"c1","object":"chat.completion.chunk","created":1,'
        '"model":"deepseek-chat","choices":[{"index":0,'
        '"delta":{"role":"assistant","content":"Hi"},"finish_reason":null}]}\n\n',
        'data: {"id":"c1","object":"chat.completion.chunk","created":1,'
        '"model":"deepseek-chat","choices":[{"index":0,'
        '"delta":{"content":" there"},"finish_reason":null}]}\n\n',
        'data: {"id":"c1","object":"chat.completion.chunk","created":1,'
        '"model":"deepseek-chat","choices":[{"index":0,"delta":{},'
        '"finish_reason":"stop"}]}\n\n',
        'data: {"id":"c1","object":"chat.completion.chunk","created":1,'
        '"model":"deepseek-chat","choices":[],"usage":{"prompt_tokens":100,'
        '"completion_tokens":20,"total_tokens":120,'
        '"prompt_cache_hit_tokens":60,"prompt_cache_miss_tokens":40,'
        '"completion_tokens_details":{"reasoning_tokens":3}}}\n\n',
        "data: [DONE]\n\n",
    ]
    with _FakeDeepSeekServer(_respond_sse_events(chat_events)) as upstream:
        handle, log_path = _start_gateway(tmp_path, upstream.base_url)
        try:
            payload = {
                "model": "deepseek-flash[1m]",
                "instructions": "You are concise.",
                "input": [
                    {
                        "type": "message",
                        "role": "user",
                        "content": [{"type": "input_text", "text": "say hi"}],
                    }
                ],
                "stream": True,
                "max_output_tokens": 64,
                "temperature": 0.1,
                "top_p": 0.95,
                "parallel_tool_calls": False,
            }
            status, headers, body = _post_json(
                f"{handle.openai_base_url}/responses", payload
            )
            assert status == 200
            assert headers["content-type"].startswith("text/event-stream")

            upstream_req = upstream.requests[0]
            assert upstream_req["path"] == "/v1/chat/completions"
            assert upstream_req["headers"]["authorization"] == "Bearer test-deepseek-key"
            forwarded = upstream_req["body"]
            assert forwarded["model"] == "deepseek-flash"
            assert forwarded["messages"] == [
                {"role": "system", "content": "You are concise."},
                {"role": "user", "content": "say hi"},
            ]
            assert forwarded["stream"] is True
            assert forwarded["stream_options"] == {"include_usage": True}
            assert forwarded["max_tokens"] == 64
            assert forwarded["temperature"] == 0.1
            assert forwarded["top_p"] == 0.95
            assert forwarded["parallel_tool_calls"] is False

            parsed = [
                (name, json.loads(data))
                for name, data in _parse_sse(body)
            ]
            event_types = [name for name, _ in parsed]
            assert event_types == [
                "response.created",
                "response.in_progress",
                "response.output_item.added",
                "response.content_part.added",
                "response.output_text.delta",
                "response.output_text.delta",
                "response.output_text.done",
                "response.content_part.done",
                "response.output_item.done",
                "response.completed",
            ]
            for index, (name, event) in enumerate(parsed):
                assert event["type"] == name
                assert event["sequence_number"] == index

            created_resp = parsed[0][1]["response"]
            assert created_resp["id"].startswith("resp_")
            assert created_resp["object"] == "response"
            assert created_resp["status"] == "in_progress"
            assert created_resp["model"] == "deepseek-flash"
            assert created_resp["output"] == []
            assert parsed[1][1]["response"]["status"] == "in_progress"

            added_item = parsed[2][1]["item"]
            assert added_item["type"] == "message"
            assert added_item["role"] == "assistant"
            assert added_item["id"].startswith("msg_")
            assert added_item["status"] == "in_progress"
            assert added_item["content"] == []
            msg_id = added_item["id"]
            output_index = parsed[2][1]["output_index"]
            assert output_index == 0

            part_added = parsed[3][1]
            assert part_added["item_id"] == msg_id
            assert part_added["output_index"] == output_index
            assert part_added["content_index"] == 0
            assert part_added["part"] == {
                "type": "output_text",
                "text": "",
                "annotations": [],
            }
            assert parsed[4][1]["delta"] == "Hi"
            assert parsed[5][1]["delta"] == " there"
            assert parsed[4][1]["item_id"] == msg_id
            assert parsed[5][1]["output_index"] == output_index
            assert parsed[6][1]["text"] == "Hi there"
            assert parsed[7][1]["part"]["text"] == "Hi there"
            done_item = parsed[8][1]["item"]
            assert done_item["id"] == msg_id
            assert done_item["status"] == "completed"
            assert done_item["content"][0]["text"] == "Hi there"

            completed = parsed[9][1]["response"]
            assert completed["status"] == "completed"
            assert completed["output"] == [done_item]
            assert completed["usage"] == {
                "input_tokens": 100,
                "input_tokens_details": {"cached_tokens": 60},
                "output_tokens": 20,
                "output_tokens_details": {"reasoning_tokens": 3},
                "total_tokens": 120,
            }

            rows = _read_rows(log_path)
            assert len(rows) == 2
            pending, terminal = rows
            assert pending["host_protocol"] == "openai_responses"
            assert pending["configured_model_id"] == "deepseek-flash[1m]"
            assert pending["model_id"] == "deepseek-flash"
            assert pending["upstream_url"] == f"{upstream.base_url}/v1/chat/completions"
            assert terminal["status"] == "completed"
            assert terminal["http_status"] == 200
            assert terminal["resolved_model_id"] == "deepseek-chat"
            assert terminal["billing_available"] is True
            assert terminal["input_includes_cache"] is True
            assert terminal["cache_miss_tokens"] == 40
            assert terminal["cache_read_tokens"] == 60
            assert terminal["cache_write_tokens"] == 0
            assert terminal["completion_tokens"] == 20
            assert terminal["prompt_tokens"] == 100
            assert terminal["total_tokens"] == 120
            assert terminal["reasoning_tokens"] == 3
            assert terminal["raw_usage"]["prompt_cache_miss_tokens"] == 40
            assert terminal["error_message"] is None
        finally:
            handle.close()


def test_route_c_responses_streaming_multi_tool_calls(tmp_path: Path) -> None:
    chat_events = [
        'data: {"id":"c2","model":"deepseek-chat","choices":[{"index":0,'
        '"delta":{"role":"assistant","content":"Checking"}}]}\n\n',
        'data: {"id":"c2","model":"deepseek-chat","choices":[{"index":0,'
        '"delta":{"tool_calls":[{"index":0,"id":"call_weather","type":"function",'
        '"function":{"name":"get_weather","arguments":""}}]}}]}\n\n',
        'data: {"id":"c2","model":"deepseek-chat","choices":[{"index":0,'
        '"delta":{"tool_calls":[{"index":1,"id":"call_time","type":"function",'
        '"function":{"name":"get_time","arguments":"{\\"tz\\":"}}]}}]}\n\n',
        'data: {"id":"c2","model":"deepseek-chat","choices":[{"index":0,'
        '"delta":{"tool_calls":[{"index":0,"type":"function",'
        '"function":{"arguments":"{\\"city\\":\\"Tokyo\\"}"}}]}}]}\n\n',
        'data: {"id":"c2","model":"deepseek-chat","choices":[{"index":0,'
        '"delta":{"tool_calls":[{"index":1,"type":"function",'
        '"function":{"arguments":"\\"UTC\\"}"}}]}}]}\n\n',
        'data: {"id":"c2","model":"deepseek-chat","choices":[{"index":0,'
        '"delta":{},"finish_reason":"tool_calls"}]}\n\n',
        'data: {"id":"c2","model":"deepseek-chat","choices":[],"usage":{'
        '"prompt_tokens":200,"completion_tokens":40,"total_tokens":240,'
        '"prompt_cache_hit_tokens":150,"prompt_cache_miss_tokens":50}}\n\n',
        "data: [DONE]\n\n",
    ]
    with _FakeDeepSeekServer(_respond_sse_events(chat_events)) as upstream:
        handle, log_path = _start_gateway(tmp_path, upstream.base_url)
        try:
            payload = {
                "model": "deepseek-flash",
                "input": "what is the weather in Tokyo right now?",
                "stream": True,
                "tools": [
                    {
                        "type": "function",
                        "name": "get_weather",
                        "description": "get weather",
                        "parameters": {"type": "object", "properties": {}},
                    },
                    {
                        "type": "function",
                        "name": "get_time",
                        "description": "get time",
                        "parameters": {"type": "object", "properties": {}},
                    },
                ],
                "tool_choice": "auto",
            }
            status, _, body = _post_json(
                f"{handle.openai_base_url}/responses", payload
            )
            assert status == 200
            parsed = [(name, json.loads(data)) for name, data in _parse_sse(body)]
            for index, (name, event) in enumerate(parsed):
                assert event["type"] == name
                assert event["sequence_number"] == index

            event_types = [name for name, _ in parsed]
            assert event_types[0] == "response.created"
            assert event_types[1] == "response.in_progress"
            assert event_types[-1] == "response.completed"
            # Text item must be closed before the first function_call item opens.
            first_fc_added_idx = next(
                i
                for i, (name, event) in enumerate(parsed)
                if name == "response.output_item.added"
                and event["item"]["type"] == "function_call"
            )
            text_done_idx = event_types.index("response.output_item.done")
            assert text_done_idx < first_fc_added_idx
            added_fc = [
                event["item"]
                for name, event in parsed
                if name == "response.output_item.added"
                and event["item"]["type"] == "function_call"
            ]
            assert len(added_fc) == 2
            assert added_fc[0]["name"] == "get_weather"
            assert added_fc[0]["call_id"] == "call_weather"
            assert added_fc[0]["id"].startswith("fc_")
            assert added_fc[1]["name"] == "get_time"
            assert added_fc[1]["call_id"] == "call_time"

            arg_deltas: dict[str, str] = {}
            for name, event in parsed:
                if name == "response.function_call_arguments.delta":
                    item_id = event["item_id"]
                    arg_deltas[item_id] = arg_deltas.get(item_id, "") + event["delta"]
            assert json.loads(arg_deltas[added_fc[0]["id"]]) == {
                "city": "Tokyo"
            }
            assert json.loads(arg_deltas[added_fc[1]["id"]]) == {"tz": "UTC"}

            done_calls = [
                event["item"]
                for name, event in parsed
                if name == "response.output_item.done"
                and event["item"]["type"] == "function_call"
            ]
            assert [item["name"] for item in done_calls] == [
                "get_weather",
                "get_time",
            ]
            assert done_calls[0]["arguments"] == '{"city":"Tokyo"}'
            assert done_calls[1]["arguments"] == '{"tz":"UTC"}'
            assert all(item["status"] == "completed" for item in done_calls)

            completed = parsed[-1][1]["response"]
            assert completed["status"] == "completed"
            assert len(completed["output"]) == 3
            assert completed["output"][0]["type"] == "message"
            assert completed["output"][0]["content"][0]["text"] == "Checking"
            assert completed["output"][1]["type"] == "function_call"
            assert completed["output"][1]["name"] == "get_weather"
            assert completed["output"][2]["type"] == "function_call"
            assert completed["output"][2]["name"] == "get_time"
            assert completed["usage"] == {
                "input_tokens": 200,
                "input_tokens_details": {"cached_tokens": 150},
                "output_tokens": 40,
                "output_tokens_details": {"reasoning_tokens": 0},
                "total_tokens": 240,
            }

            terminal = _read_rows(log_path)[1]
            assert terminal["host_protocol"] == "openai_responses"
            assert terminal["status"] == "completed"
            assert terminal["billing_available"] is True
            assert terminal["input_includes_cache"] is True
            assert terminal["cache_miss_tokens"] == 50
            assert terminal["cache_read_tokens"] == 150
            assert terminal["cache_write_tokens"] == 0
            assert terminal["completion_tokens"] == 40
            assert terminal["prompt_tokens"] == 200
            assert terminal["total_tokens"] == 240
            assert terminal["resolved_model_id"] == "deepseek-chat"
        finally:
            handle.close()


def test_route_c_responses_non_streaming(tmp_path: Path) -> None:
    chat_completion = {
        "id": "chatcmpl-9",
        "object": "chat.completion",
        "created": 1,
        "model": "deepseek-chat",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "Hi there"},
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": 50,
            "completion_tokens": 10,
            "total_tokens": 60,
            "prompt_cache_hit_tokens": 20,
            "prompt_cache_miss_tokens": 30,
        },
    }
    with _FakeDeepSeekServer(_respond_json(200, chat_completion)) as upstream:
        handle, log_path = _start_gateway(tmp_path, upstream.base_url)
        try:
            status, _, body = _post_json(
                f"{handle.openai_base_url}/responses",
                {"model": "deepseek-flash", "input": "hello", "stream": False},
            )
            assert status == 200
            response = json.loads(body.decode("utf-8"))
            assert response["object"] == "response"
            assert response["status"] == "completed"
            assert response["model"] == "deepseek-flash"
            assert len(response["output"]) == 1
            assert response["output"][0]["type"] == "message"
            assert response["output"][0]["content"][0]["text"] == "Hi there"
            assert response["usage"] == {
                "input_tokens": 50,
                "input_tokens_details": {"cached_tokens": 20},
                "output_tokens": 10,
                "output_tokens_details": {"reasoning_tokens": 0},
                "total_tokens": 60,
            }
            forwarded = upstream.requests[0]["body"]
            assert forwarded["stream"] is False
            assert "stream_options" not in forwarded
            assert forwarded["messages"] == [{"role": "user", "content": "hello"}]

            terminal = _read_rows(log_path)[1]
            assert terminal["status"] == "completed"
            assert terminal["billing_available"] is True
            assert terminal["cache_miss_tokens"] == 30
            assert terminal["cache_read_tokens"] == 20
            assert terminal["completion_tokens"] == 10
            assert terminal["prompt_tokens"] == 50
            assert terminal["total_tokens"] == 60
        finally:
            handle.close()


def test_responses_translation_stats_recorded_in_handle_and_terminal_rows(
    tmp_path: Path,
) -> None:
    chat_completion = {
        "id": "chatcmpl-stats",
        "object": "chat.completion",
        "model": "deepseek-chat",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "ok"},
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": 20,
            "completion_tokens": 4,
            "total_tokens": 24,
            "prompt_cache_hit_tokens": 5,
            "prompt_cache_miss_tokens": 15,
        },
    }
    stream_events = [
        'data: {"id":"c-stats","model":"deepseek-chat","choices":[{"index":0,'
        '"delta":{"role":"assistant","content":"hi"},"finish_reason":"stop"}]}\n\n',
        'data: {"id":"c-stats","model":"deepseek-chat","choices":[],"usage":{'
        '"prompt_tokens":10,"completion_tokens":2,"total_tokens":12,'
        '"prompt_cache_hit_tokens":3,"prompt_cache_miss_tokens":7}}\n\n',
        "data: [DONE]\n\n",
    ]

    def responder(handler: BaseHTTPRequestHandler, record: dict[str, Any]) -> None:
        body = record["body"] or {}
        if body.get("stream") is True:
            _write_raw_response(
                handler,
                status=200,
                content_type="text/event-stream",
                body="".join(stream_events).encode("utf-8"),
            )
        else:
            _write_raw_response(
                handler,
                status=200,
                content_type="application/json",
                body=json.dumps(chat_completion).encode("utf-8"),
            )

    anomalous_input = [
        {
            "type": "message",
            "role": "user",
            "content": [{"type": "input_text", "text": "go"}],
        },
        {
            "type": "function_call",
            "call_id": "call_1",
            "name": "read",
            "arguments": "{}",
        },
        {
            "type": "message",
            "role": "developer",
            "content": [{"type": "input_text", "text": "hook feedback"}],
        },
        {
            "type": "function_call_output",
            "call_id": "call_1",
            "output": "r1",
        },
        {
            "type": "function_call",
            "call_id": "call_2",
            "name": "read",
            "arguments": "{}",
        },
        {
            "type": "function_call_output",
            "call_id": "call_2",
            "output": "r2",
        },
        {
            "type": "function_call_output",
            "call_id": "call_2",
            "output": "r2-dup",
        },
        {
            "type": "function_call_output",
            "call_id": "call_orphan",
            "output": "stray",
        },
        {
            "type": "function_call",
            "call_id": "call_3",
            "name": "read",
            "arguments": "{}",
        },
    ]
    expected_anomalies = {
        "reordered_tool_results": 1,
        "synthesized_missing_tool_results": 1,
        "dropped_orphaned_tool_results": 1,
        "deduped_tool_results": 1,
    }
    zero_anomalies = {
        "reordered_tool_results": 0,
        "synthesized_missing_tool_results": 0,
        "dropped_orphaned_tool_results": 0,
        "deduped_tool_results": 0,
    }

    with _FakeDeepSeekServer(responder) as upstream:
        handle, log_path = _start_gateway(tmp_path, upstream.base_url)
        try:
            status, _, body = _post_json(
                f"{handle.openai_base_url}/responses",
                {
                    "model": "deepseek-flash",
                    "stream": False,
                    "input": anomalous_input,
                },
            )
            assert status == 200
            assert json.loads(body.decode("utf-8"))["status"] == "completed"

            forwarded = upstream.requests[0]["body"]
            assert forwarded["messages"] == [
                {"role": "user", "content": "go"},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "read", "arguments": "{}"},
                        }
                    ],
                },
                {"role": "tool", "tool_call_id": "call_1", "content": "r1"},
                {"role": "system", "content": "hook feedback"},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_2",
                            "type": "function",
                            "function": {"name": "read", "arguments": "{}"},
                        }
                    ],
                },
                {"role": "tool", "tool_call_id": "call_2", "content": "r2"},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_3",
                            "type": "function",
                            "function": {"name": "read", "arguments": "{}"},
                        }
                    ],
                },
                {"role": "tool", "tool_call_id": "call_3", "content": ""},
            ]

            terminals = [
                row for row in _read_rows(log_path) if row["revision"] == 1
            ]
            assert len(terminals) == 1
            assert terminals[0]["host_protocol"] == "openai_responses"
            assert terminals[0]["status"] == "completed"
            assert terminals[0]["translation_stats"] == expected_anomalies
            assert terminals[0]["translation_anomalies"] == expected_anomalies
            assert handle.translation_stats() == {
                "requests_translated": 1,
                **expected_anomalies,
            }

            # A clean streaming request adds no anomalies but counts as translated.
            status, _, body = _post_json(
                f"{handle.openai_base_url}/responses",
                {
                    "model": "deepseek-flash",
                    "stream": True,
                    "input": "hello",
                },
            )
            assert status == 200
            assert "response.completed" in body.decode("utf-8")

            terminals = [
                row for row in _read_rows(log_path) if row["revision"] == 1
            ]
            assert len(terminals) == 2
            assert terminals[1]["status"] == "completed"
            assert terminals[1]["translation_stats"] == zero_anomalies
            assert "translation_anomalies" not in terminals[1]
            cumulative = handle.translation_stats()
            assert cumulative == {
                "requests_translated": 2,
                **expected_anomalies,
            }
            cumulative["requests_translated"] = 999
            assert handle.translation_stats()["requests_translated"] == 2
        finally:
            handle.close()


# ---------------------------------------------------------------------------
# 6. Health endpoint + graceful drain on close()
# ---------------------------------------------------------------------------


def test_healthz_and_close_drains_inflight_requests(tmp_path: Path) -> None:
    upstream_received = threading.Event()
    release = threading.Event()

    def responder(handler: BaseHTTPRequestHandler, record: dict[str, Any]) -> None:
        upstream_received.set()
        release.wait(timeout=10.0)
        payload = {
            "id": "chatcmpl-slow",
            "object": "chat.completion",
            "model": "deepseek-chat",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "slow ok"},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": 11,
                "completion_tokens": 3,
                "total_tokens": 14,
                "prompt_cache_hit_tokens": 1,
                "prompt_cache_miss_tokens": 10,
            },
        }
        _write_raw_response(
            handler,
            status=200,
            content_type="application/json",
            body=json.dumps(payload).encode("utf-8"),
        )

    with _FakeDeepSeekServer(responder) as upstream:
        handle, log_path = _start_gateway(tmp_path, upstream.base_url)
        client_result: dict[str, Any] = {}

        def run_client() -> None:
            client_result["value"] = _post_json(
                f"{handle.openai_base_url}/chat/completions",
                {
                    "model": "deepseek-chat",
                    "messages": [{"role": "user", "content": "slow"}],
                },
                timeout=20.0,
            )

        client_thread = threading.Thread(target=run_client, daemon=True)
        client_thread.start()
        assert upstream_received.wait(timeout=5.0)

        health_status, health_payload = _get_json(f"{handle.base_url}/healthz")
        assert health_status == 200
        assert health_payload == {
            "status": "ok",
            "upstream": upstream.base_url,
            "inflight": 1,
        }

        # Pending row must already be on disk before upstream responds.
        pending_rows = _read_rows(log_path)
        assert len(pending_rows) == 1
        assert pending_rows[0]["revision"] == 0
        assert pending_rows[0]["status"] == "pending"

        close_thread = threading.Thread(
            target=lambda: handle.close(drain_timeout=10.0), daemon=True
        )
        close_thread.start()
        time.sleep(0.15)
        assert close_thread.is_alive()
        release.set()
        close_thread.join(timeout=10.0)
        assert not close_thread.is_alive()
        client_thread.join(timeout=10.0)
        assert not client_thread.is_alive()

        status, _, body = client_result["value"]
        assert status == 200
        assert (
            json.loads(body.decode("utf-8"))["choices"][0]["message"]["content"]
            == "slow ok"
        )

        rows = _read_rows(log_path)
        assert len(rows) == 2
        assert rows[1]["status"] == "completed"
        assert rows[1]["billing_available"] is True
        assert rows[1]["cache_miss_tokens"] == 10
        assert rows[1]["cache_read_tokens"] == 1
        assert rows[1]["completion_tokens"] == 3
        assert rows[1]["prompt_tokens"] == 11
        assert rows[1]["total_tokens"] == 14
        # close() is idempotent.
        handle.close()


# ---------------------------------------------------------------------------
# 7. Responses tool output image sanitization + upstream payload budget
# ---------------------------------------------------------------------------


def _synthetic_png_data_uri(raw_bytes: int) -> tuple[str, str]:
    pattern = bytes(range(256))
    raw = (pattern * ((raw_bytes // len(pattern)) + 1))[:raw_bytes]
    encoded = base64.b64encode(raw).decode("ascii")
    return f"data:image/png;base64,{encoded}", encoded


def test_responses_tool_output_image_block_not_json_serialized() -> None:
    data_uri, base64_payload = _synthetic_png_data_uri(405_470)
    body = {
        "model": "deepseek-flash",
        "stream": False,
        "input": [
            {
                "type": "function_call",
                "call_id": "call_img",
                "name": "view_image",
                "arguments": "{}",
            },
            {
                "type": "function_call_output",
                "call_id": "call_img",
                "output": [
                    {"type": "input_text", "text": "screenshot captured"},
                    {"type": "input_image", "image_url": data_uri},
                    {"type": "input_text", "text": "caption: button visible"},
                ],
            },
        ],
    }
    stats_one: dict[str, int] = {}
    chat_one = translate_responses_request_to_chat(body, stats_out=stats_one)
    tool_messages = [
        message for message in chat_one["messages"] if message["role"] == "tool"
    ]
    assert len(tool_messages) == 1
    content = tool_messages[0]["content"]
    assert len(content.encode("utf-8")) < 512
    assert data_uri not in content
    assert base64_payload[:64] not in content
    assert base64_payload[1000:1064] not in content
    assert "screenshot captured" in content
    assert "caption: button visible" in content
    assert _MOD._OMITTED_IMAGE_PLACEHOLDER in content
    assert stats_one["omitted_image_blocks"] == 1
    assert stats_one["omitted_image_bytes"] == len(data_uri)
    assert base64_payload[:64] not in json.dumps(stats_one)

    stats_two: dict[str, int] = {}
    chat_two = translate_responses_request_to_chat(body, stats_out=stats_two)
    assert chat_two == chat_one
    assert stats_two == stats_one


def test_responses_four_large_tool_images_stay_within_budget(tmp_path: Path) -> None:
    sizes = (302_106, 302_106, 302_106, 302_105)
    assert sum(sizes) == 1_208_423
    images = [_synthetic_png_data_uri(size) for size in sizes]
    input_items: list[dict[str, Any]] = [
        {
            "type": "message",
            "role": "user",
            "content": [{"type": "input_text", "text": "inspect screenshots"}],
        }
    ]
    for index, (data_uri, _payload) in enumerate(images):
        call_id = f"call_img_{index}"
        input_items.append(
            {
                "type": "function_call",
                "call_id": call_id,
                "name": "view_image",
                "arguments": "{}",
            }
        )
        input_items.append(
            {
                "type": "function_call_output",
                "call_id": call_id,
                "output": [
                    {"type": "input_text", "text": f"screenshot {index}"},
                    {"type": "input_image", "image_url": data_uri},
                ],
            }
        )
    chat_completion = {
        "id": "chatcmpl-img",
        "object": "chat.completion",
        "model": "deepseek-chat",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "ok"},
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": 20,
            "completion_tokens": 4,
            "total_tokens": 24,
            "prompt_cache_hit_tokens": 5,
            "prompt_cache_miss_tokens": 15,
        },
    }
    expected_bytes = sum(len(data_uri) for data_uri, _payload in images)
    with _FakeDeepSeekServer(_respond_json(200, chat_completion)) as upstream:
        handle, log_path = _start_gateway(tmp_path, upstream.base_url)
        try:
            status, _, response_body = _post_json(
                f"{handle.openai_base_url}/responses",
                {
                    "model": "deepseek-flash",
                    "stream": False,
                    "input": input_items,
                },
            )
            assert status == 200, response_body
            assert len(upstream.requests) == 1
            upstream_raw = upstream.requests[0]["raw_body"]
            assert len(upstream_raw) < 4_096
            forwarded = upstream.requests[0]["body"]
            tool_contents = [
                message["content"]
                for message in forwarded["messages"]
                if message["role"] == "tool"
            ]
            assert len(tool_contents) == 4
            combined = "\n".join(tool_contents)
            for index in range(4):
                assert f"screenshot {index}" in combined
            for _data_uri, payload in images:
                assert payload[:64] not in combined
                assert payload[1000:1064] not in combined

            terminals = [
                row for row in _read_rows(log_path) if row["revision"] == 1
            ]
            assert len(terminals) == 1
            assert terminals[0]["status"] == "completed"
            assert (
                terminals[0]["translation_stats"]["omitted_image_blocks"] == 4
            )
            assert (
                terminals[0]["translation_stats"]["omitted_image_bytes"]
                == expected_bytes
            )
            cumulative = handle.translation_stats()
            assert cumulative["omitted_image_blocks"] == 4
            assert cumulative["omitted_image_bytes"] == expected_bytes
            log_text = log_path.read_text(encoding="utf-8")
            for _data_uri, payload in images:
                assert payload[:64] not in log_text
                assert payload[1000:1064] not in log_text
        finally:
            handle.close()


def test_responses_plain_text_and_interleaved_tool_outputs_unchanged() -> None:
    structured = {"ok": True, "count": 2}
    body = {
        "model": "deepseek-flash",
        "input": [
            {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": "go"}],
            },
            {
                "type": "function_call",
                "call_id": "call_txt",
                "name": "read",
                "arguments": "{}",
            },
            {
                "type": "message",
                "role": "developer",
                "content": [{"type": "input_text", "text": "hook"}],
            },
            {
                "type": "function_call_output",
                "call_id": "call_txt",
                "output": "plain output",
            },
            {
                "type": "function_call",
                "call_id": "call_blocks",
                "name": "read",
                "arguments": "{}",
            },
            {
                "type": "function_call_output",
                "call_id": "call_blocks",
                "output": [
                    {"type": "input_text", "text": "line one"},
                    {"type": "output_text", "text": "line two"},
                ],
            },
            {
                "type": "function_call",
                "call_id": "call_json",
                "name": "read",
                "arguments": "{}",
            },
            {
                "type": "function_call_output",
                "call_id": "call_json",
                "output": structured,
            },
        ],
    }
    stats: dict[str, int] = {}
    chat = translate_responses_request_to_chat(body, stats_out=stats)
    assert chat["messages"] == [
        {"role": "user", "content": "go"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_txt",
                    "type": "function",
                    "function": {"name": "read", "arguments": "{}"},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_txt", "content": "plain output"},
        {"role": "system", "content": "hook"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_blocks",
                    "type": "function",
                    "function": {"name": "read", "arguments": "{}"},
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call_blocks",
            "content": "line one\nline two",
        },
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_json",
                    "type": "function",
                    "function": {"name": "read", "arguments": "{}"},
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call_json",
            "content": json.dumps(structured, ensure_ascii=False),
        },
    ]
    assert stats == {
        "reordered_tool_results": 1,
        "synthesized_missing_tool_results": 0,
        "dropped_orphaned_tool_results": 0,
        "deduped_tool_results": 0,
    }
    assert "omitted_image_blocks" not in stats
    assert "omitted_image_bytes" not in stats


def test_upstream_oversized_request_rejected_before_send(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(_MOD, "_MAX_UPSTREAM_REQUEST_BYTES", 128)
    with _FakeDeepSeekServer(_respond_json(200, {"ok": True})) as upstream:
        handle, log_path = _start_gateway(tmp_path, upstream.base_url)
        try:
            status, _, body = _post_json(
                f"{handle.openai_base_url}/responses",
                {
                    "model": "deepseek-flash",
                    "stream": False,
                    "input": "x" * 1000,
                },
            )
            assert status == 413, body
            error_payload = json.loads(body.decode("utf-8"))
            assert "exceeds gateway limit" in error_payload["error"]["message"]
            assert upstream.requests == []
            rows = _read_rows(log_path)
            assert len(rows) == 2
            pending, terminal = rows
            assert pending["revision"] == 0
            assert pending["lifecycle"] == "pending"
            assert terminal["attempt_id"] == pending["attempt_id"]
            assert terminal["revision"] == 1
            assert terminal["lifecycle"] == "terminal"
            assert terminal["status"] == "error"
            assert terminal["http_status"] == 413
            assert terminal["billing_available"] is False
            assert terminal["prompt_tokens"] is None
            assert terminal["completion_tokens"] is None
            assert terminal["total_tokens"] is None
            assert "exceeds gateway limit" in terminal["error_message"]
        finally:
            handle.close()


# ---------------------------------------------------------------------------
# 8. Thinking/reasoning evidence, synthesized call IDs, response-call batches
# ---------------------------------------------------------------------------


def _sha32(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:32]


def test_thinking_config_and_request_reasoning_evidence_helpers() -> None:
    anthropic_body = {
        "model": "deepseek-flash",
        "thinking": {"type": "enabled", "budget_tokens": 1024},
        "output_config": {"effort": "high"},
        "messages": [
            {"role": "user", "content": "hi"},
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "thinking",
                        "thinking": "ANTHROPIC_SECRET_THOUGHT",
                        "signature": "signed-blob",
                    },
                    {"type": "redacted_thinking", "data": "opaque"},
                    {"type": "text", "text": "answer"},
                ],
            },
        ],
    }
    anthropic_config = _MOD._extract_thinking_config(
        anthropic_body, host_protocol="anthropic_messages"
    )
    assert anthropic_config == {
        "thinking": {"type": "enabled", "budget_tokens": 1024},
        "output_config": {"effort": "high"},
    }
    anthropic_evidence = _MOD._extract_request_reasoning_evidence(
        anthropic_body, host_protocol="anthropic_messages"
    )
    assert anthropic_evidence == {
        "thinking_config": anthropic_config,
        "request_reasoning_present": True,
        "request_reasoning_item_count": 2,
        "request_reasoning_chars": len("ANTHROPIC_SECRET_THOUGHT"),
        "request_reasoning_sha256": _sha32("ANTHROPIC_SECRET_THOUGHT"),
        "request_reasoning_dropped_in_translation": 0,
    }
    assert "ANTHROPIC_SECRET_THOUGHT" not in json.dumps(anthropic_evidence)
    assert "signed-blob" not in json.dumps(anthropic_evidence)

    chat_body = {
        "model": "deepseek-reasoner",
        "thinking": {"type": "enabled", "budget_tokens": 256},
        "reasoning_effort": "high",
        "messages": [
            {"role": "user", "content": "hi"},
            {
                "role": "assistant",
                "content": "answer",
                "reasoning_content": "CHAT_SECRET_REASONING",
            },
            {"role": "assistant", "content": "empty", "reasoning_content": ""},
        ],
    }
    chat_config = _MOD._extract_thinking_config(
        chat_body, host_protocol="openai_chat"
    )
    assert chat_config == {
        "thinking": {"type": "enabled", "budget_tokens": 256},
        "reasoning_effort": "high",
    }
    chat_evidence = _MOD._extract_request_reasoning_evidence(
        chat_body, host_protocol="openai_chat"
    )
    assert chat_evidence["request_reasoning_present"] is True
    assert chat_evidence["request_reasoning_item_count"] == 1
    assert chat_evidence["request_reasoning_chars"] == len(
        "CHAT_SECRET_REASONING"
    )
    assert chat_evidence["request_reasoning_sha256"] == _sha32(
        "CHAT_SECRET_REASONING"
    )
    assert chat_evidence["request_reasoning_dropped_in_translation"] == 0
    assert "CHAT_SECRET_REASONING" not in json.dumps(chat_evidence)

    responses_body = {
        "model": "deepseek-reasoner",
        "reasoning": {"effort": "high", "summary": "auto"},
        "reasoning_effort": "high",
        "input": [
            {"type": "message", "role": "user", "content": "hi"},
            {
                "type": "reasoning",
                "id": "rs_1",
                "summary": [
                    {"type": "summary_text", "text": "RESPONSES_SUMMARY_SECRET"}
                ],
                "encrypted_content": "ENCRYPTED_SECRET",
            },
            {"type": "item_reference", "id": "rs_ref"},
        ],
    }
    responses_config = _MOD._extract_thinking_config(
        responses_body, host_protocol="openai_responses"
    )
    assert responses_config == {
        "reasoning": {"effort": "high", "summary": "auto"},
        "reasoning_effort": "high",
    }
    responses_evidence = _MOD._extract_request_reasoning_evidence(
        responses_body, host_protocol="openai_responses"
    )
    assert responses_evidence["request_reasoning_present"] is True
    assert responses_evidence["request_reasoning_item_count"] == 2
    assert responses_evidence["request_reasoning_chars"] == len(
        "RESPONSES_SUMMARY_SECRET"
    )
    assert responses_evidence["request_reasoning_sha256"] == _sha32(
        "RESPONSES_SUMMARY_SECRET"
    )
    assert responses_evidence["request_reasoning_dropped_in_translation"] == 2
    serialized = json.dumps(responses_evidence)
    assert "RESPONSES_SUMMARY_SECRET" not in serialized
    assert "ENCRYPTED_SECRET" not in serialized

    for protocol in ("anthropic_messages", "openai_chat", "openai_responses"):
        assert _MOD._extract_thinking_config(
            {"model": "deepseek-chat"}, host_protocol=protocol
        ) is None
        empty = _MOD._extract_request_reasoning_evidence(
            {"model": "deepseek-chat"}, host_protocol=protocol
        )
        assert empty == {
            "thinking_config": None,
            "request_reasoning_present": False,
            "request_reasoning_item_count": 0,
            "request_reasoning_chars": 0,
            "request_reasoning_sha256": None,
            "request_reasoning_dropped_in_translation": 0,
        }


def test_translate_responses_request_meta_tracks_synthesis_and_drops() -> None:
    stats: dict[str, int] = {}
    meta: dict[str, Any] = {}
    chat = translate_responses_request_to_chat(
        {
            "model": "deepseek-flash",
            "input": [
                {"type": "message", "role": "user", "content": "go"},
                {
                    "type": "reasoning",
                    "id": "rs_1",
                    "summary": [{"type": "summary_text", "text": "hidden"}],
                },
                {"type": "item_reference", "id": "rs_2"},
                {
                    "type": "function_call",
                    "call_id": "call_missing",
                    "name": "read",
                    "arguments": "{}",
                },
                {
                    "type": "function_call",
                    "call_id": "call_done",
                    "name": "read",
                    "arguments": "{}",
                },
                {
                    "type": "function_call_output",
                    "call_id": "call_done",
                    "output": "ok",
                },
            ],
        },
        stats_out=stats,
        translation_meta_out=meta,
    )
    assert meta == {
        "synthesized_missing_tool_call_ids": ["call_missing"],
        "dropped_reasoning_items": 2,
    }
    assert set(stats) == set(_MOD._TRANSLATION_ANOMALY_KEYS)
    tool_ids = [
        message.get("tool_call_id")
        for message in chat["messages"]
        if message["role"] == "tool"
    ]
    assert tool_ids == ["call_missing", "call_done"]

    synthesized: list[str] = []
    messages = [
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_x",
                    "type": "function",
                    "function": {"name": "read", "arguments": "{}"},
                }
            ],
        }
    ]
    _MOD._normalize_tool_call_adjacency(
        messages, synthesized_call_ids_out=synthesized
    )
    assert synthesized == ["call_x"]


def test_responses_logs_synthesized_flag_and_drops_plaintext_reasoning(
    tmp_path: Path,
) -> None:
    upstream_payload = {
        "id": "chatcmpl-synth",
        "object": "chat.completion",
        "model": "deepseek-flash",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "ok"},
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": 20,
            "completion_tokens": 4,
            "total_tokens": 24,
            "prompt_cache_hit_tokens": 5,
            "prompt_cache_miss_tokens": 15,
        },
    }
    secret_reasoning = "RESPONSES_REQUEST_SECRET_THOUGHT"
    with _FakeDeepSeekServer(_respond_json(200, upstream_payload)) as upstream:
        handle, log_path = _start_gateway(tmp_path, upstream.base_url)
        try:
            payload = {
                "model": "deepseek-flash",
                "stream": False,
                "input": [
                    {"type": "message", "role": "user", "content": "go"},
                    {
                        "type": "reasoning",
                        "id": "rs_1",
                        "summary": [
                            {"type": "summary_text", "text": secret_reasoning}
                        ],
                    },
                    {"type": "item_reference", "id": "rs_ref"},
                    {
                        "type": "function_call",
                        "call_id": "call_missing",
                        "name": "read",
                        "arguments": "{}",
                    },
                    {
                        "type": "function_call",
                        "call_id": "call_done",
                        "name": "read",
                        "arguments": "{}",
                    },
                    {
                        "type": "function_call_output",
                        "call_id": "call_done",
                        "output": "ok",
                    },
                    {
                        "type": "custom_tool_call_output",
                        "call_id": "call_custom",
                        "output": "custom",
                    },
                ],
            }
            status, _, body = _post_json(
                f"{handle.openai_base_url}/responses", payload
            )
            assert status == 200, body
            terminal = _read_rows(log_path)[1]
            assert terminal["status"] == "completed"
            assert terminal["has_synthesized_empty_tool_result"] is True
            assert terminal["synthesized_missing_tool_call_ids"] == [
                "call_missing"
            ]
            evidence = terminal["reasoning_evidence"]
            assert evidence["request_reasoning_present"] is True
            assert evidence["request_reasoning_item_count"] == 2
            assert evidence["request_reasoning_chars"] == len(secret_reasoning)
            assert evidence["request_reasoning_sha256"] == _sha32(
                secret_reasoning
            )
            assert evidence["request_reasoning_dropped_in_translation"] >= 1
            assert evidence["request_reasoning_dropped_in_translation"] == 2
            assert evidence["response_reasoning_present"] is False
            assert evidence["response_reasoning_chars"] == 0
            assert evidence["response_reasoning_sha256"] is None
            batch = terminal["response_call_batch"]
            assert terminal["upstream_response_id"] == "chatcmpl-synth"
            assert batch["upstream_response_id"] == "chatcmpl-synth"
            assert batch["decision_batch_id"] == "chatcmpl-synth"
            assert batch["emitted_tool_call_ids"] == []
            assert batch["observed_tool_result_call_ids"] == [
                "call_done",
                "call_custom",
            ]
            log_text = log_path.read_text(encoding="utf-8")
            assert secret_reasoning not in log_text
            assert secret_reasoning not in body.decode("utf-8")
        finally:
            handle.close()


def test_anthropic_json_and_streaming_reasoning_and_batch(tmp_path: Path) -> None:
    request_secret = "ANTHROPIC_REQUEST_SECRET"
    request_payload = {
        "model": "deepseek-flash",
        "max_tokens": 64,
        "thinking": {"type": "enabled", "budget_tokens": 512},
        "output_config": {"effort": "high"},
        "messages": [
            {"role": "user", "content": "go"},
            {
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": request_secret},
                    {"type": "tool_use", "id": "toolu_prev", "name": "Read", "input": {}},
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "toolu_prev",
                        "content": "r",
                    },
                    {
                        "type": "tool_result",
                        "tool_use_id": "toolu_prev",
                        "content": "dup",
                    },
                    {
                        "type": "tool_result",
                        "tool_use_id": "toolu_other",
                        "content": "r2",
                    },
                ],
            },
        ],
    }
    response_secret = "ANTHROPIC_RESPONSE_THOUGHT"

    json_payload = {
        "id": "msg_anthropic_json",
        "type": "message",
        "role": "assistant",
        "model": "deepseek-flash",
        "content": [
            {"type": "thinking", "thinking": response_secret},
            {"type": "redacted_thinking", "data": "opaque"},
            {"type": "text", "text": "ok"},
            {"type": "tool_use", "id": "toolu_out_1", "name": "Read", "input": {}},
            {"type": "tool_use", "id": "toolu_out_2", "name": "Read", "input": {}},
            {"type": "tool_use", "id": "toolu_out_1", "name": "Read", "input": {}},
        ],
        "stop_reason": "tool_use",
        "usage": {"input_tokens": 10, "output_tokens": 5},
    }
    with _FakeDeepSeekServer(_respond_json(200, json_payload)) as upstream:
        handle, log_path = _start_gateway(tmp_path, upstream.base_url)
        try:
            payload = dict(request_payload, stream=False)
            status, _, _ = _post_json(
                f"{handle.anthropic_base_url}/v1/messages", payload
            )
            assert status == 200
            terminal = _read_rows(log_path)[1]
            assert terminal["status"] == "completed"
            assert terminal["upstream_response_id"] == "msg_anthropic_json"
            batch = terminal["response_call_batch"]
            assert batch["upstream_response_id"] == "msg_anthropic_json"
            assert batch["decision_batch_id"] == "msg_anthropic_json"
            assert batch["emitted_tool_call_ids"] == [
                "toolu_out_1",
                "toolu_out_2",
            ]
            assert batch["observed_tool_result_call_ids"] == [
                "toolu_prev",
                "toolu_other",
            ]
            assert terminal["has_synthesized_empty_tool_result"] is False
            assert terminal["synthesized_missing_tool_call_ids"] == []
            evidence = terminal["reasoning_evidence"]
            assert evidence["thinking_config"] == {
                "thinking": {"type": "enabled", "budget_tokens": 512},
                "output_config": {"effort": "high"},
            }
            assert evidence["request_reasoning_present"] is True
            assert evidence["request_reasoning_item_count"] == 1
            assert evidence["request_reasoning_chars"] == len(request_secret)
            assert evidence["request_reasoning_sha256"] == _sha32(request_secret)
            assert evidence["request_reasoning_dropped_in_translation"] == 0
            assert evidence["response_reasoning_present"] is True
            assert evidence["response_reasoning_chars"] == len(response_secret)
            assert evidence["response_reasoning_sha256"] == _sha32(
                response_secret
            )
            log_text = log_path.read_text(encoding="utf-8")
            assert request_secret not in log_text
            assert response_secret not in log_text
        finally:
            handle.close()

    stream_part_1 = "ANTHROPIC_STREAM_A"
    stream_part_2 = "ANTHROPIC_STREAM_B"
    sse_events = [
        'event: message_start\n'
        'data: {"type":"message_start","message":{"id":"msg_anthropic_stream",'
        '"type":"message","role":"assistant","model":"deepseek-flash","content":[],'
        '"usage":{"input_tokens":30,"output_tokens":1}}}\n\n',
        'event: content_block_start\n'
        'data: {"type":"content_block_start","index":0,'
        '"content_block":{"type":"thinking","thinking":""}}\n\n',
        'event: content_block_delta\n'
        'data: {"type":"content_block_delta","index":0,'
        '"delta":{"type":"thinking_delta","thinking":"' + stream_part_1 + '"}}\n\n',
        'event: content_block_delta\n'
        'data: {"type":"content_block_delta","index":0,'
        '"delta":{"type":"thinking_delta","thinking":"' + stream_part_2 + '"}}\n\n',
        'event: content_block_stop\n'
        'data: {"type":"content_block_stop","index":0}\n\n',
        'event: content_block_start\n'
        'data: {"type":"content_block_start","index":1,'
        '"content_block":{"type":"redacted_thinking","data":"opaque"}}\n\n',
        'event: content_block_start\n'
        'data: {"type":"content_block_start","index":2,'
        '"content_block":{"type":"tool_use","id":"toolu_s1","name":"Read","input":{}}}\n\n',
        'event: content_block_start\n'
        'data: {"type":"content_block_start","index":3,'
        '"content_block":{"type":"tool_use","id":"toolu_s2","name":"Read","input":{}}}\n\n',
        'event: message_delta\n'
        'data: {"type":"message_delta","delta":{"stop_reason":"tool_use"},'
        '"usage":{"output_tokens":9}}\n\n',
        'event: message_stop\n'
        'data: {"type":"message_stop"}\n\n',
    ]
    with _FakeDeepSeekServer(_respond_sse_events(sse_events)) as upstream:
        handle, log_path = _start_gateway(
            tmp_path / "anthropic_stream", upstream.base_url
        )
        try:
            payload = dict(request_payload, stream=True)
            status, _, _ = _post_json(
                f"{handle.anthropic_base_url}/v1/messages", payload
            )
            assert status == 200
            terminal = _read_rows(log_path)[1]
            assert terminal["status"] == "completed"
            assert terminal["upstream_response_id"] == "msg_anthropic_stream"
            batch = terminal["response_call_batch"]
            assert batch["decision_batch_id"] == "msg_anthropic_stream"
            assert batch["emitted_tool_call_ids"] == ["toolu_s1", "toolu_s2"]
            assert batch["observed_tool_result_call_ids"] == [
                "toolu_prev",
                "toolu_other",
            ]
            evidence = terminal["reasoning_evidence"]
            combined = stream_part_1 + stream_part_2
            assert evidence["response_reasoning_present"] is True
            assert evidence["response_reasoning_chars"] == len(combined)
            assert evidence["response_reasoning_sha256"] == _sha32(combined)
            log_text = log_path.read_text(encoding="utf-8")
            assert request_secret not in log_text
            assert stream_part_1 not in log_text
            assert stream_part_2 not in log_text
        finally:
            handle.close()


def test_chat_json_and_streaming_reasoning_and_batch(tmp_path: Path) -> None:
    request_secret = "CHAT_REQUEST_SECRET"
    request_payload = {
        "model": "deepseek-reasoner",
        "thinking": {"type": "enabled", "budget_tokens": 256},
        "reasoning_effort": "high",
        "messages": [
            {"role": "user", "content": "go"},
            {
                "role": "assistant",
                "content": "answer",
                "reasoning_content": request_secret,
            },
            {"role": "tool", "tool_call_id": "call_obs_1", "content": "r1"},
            {"role": "tool", "tool_call_id": "call_obs_2", "content": "r2"},
            {"role": "tool", "tool_call_id": "call_obs_1", "content": "dup"},
        ],
    }
    response_secret = "CHAT_RESPONSE_REASONING"
    json_payload = {
        "id": "chatcmpl-chat-json",
        "object": "chat.completion",
        "model": "deepseek-reasoner",
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": "ok",
                    "reasoning_content": response_secret,
                    "tool_calls": [
                        {
                            "id": "call_out_1",
                            "type": "function",
                            "function": {"name": "f", "arguments": "{}"},
                        },
                        {
                            "id": "call_out_2",
                            "type": "function",
                            "function": {"name": "f", "arguments": "{}"},
                        },
                    ],
                },
                "finish_reason": "tool_calls",
            }
        ],
        "usage": {
            "prompt_tokens": 10,
            "completion_tokens": 5,
            "total_tokens": 15,
            "prompt_cache_hit_tokens": 2,
            "prompt_cache_miss_tokens": 8,
        },
    }
    with _FakeDeepSeekServer(_respond_json(200, json_payload)) as upstream:
        handle, log_path = _start_gateway(tmp_path, upstream.base_url)
        try:
            payload = dict(request_payload, stream=False)
            status, _, _ = _post_json(
                f"{handle.openai_base_url}/chat/completions", payload
            )
            assert status == 200
            terminal = _read_rows(log_path)[1]
            assert terminal["status"] == "completed"
            assert terminal["upstream_response_id"] == "chatcmpl-chat-json"
            batch = terminal["response_call_batch"]
            assert batch["upstream_response_id"] == "chatcmpl-chat-json"
            assert batch["decision_batch_id"] == "chatcmpl-chat-json"
            assert batch["emitted_tool_call_ids"] == [
                "call_out_1",
                "call_out_2",
            ]
            assert batch["observed_tool_result_call_ids"] == [
                "call_obs_1",
                "call_obs_2",
            ]
            assert terminal["has_synthesized_empty_tool_result"] is False
            assert terminal["synthesized_missing_tool_call_ids"] == []
            evidence = terminal["reasoning_evidence"]
            assert evidence["thinking_config"] == {
                "thinking": {"type": "enabled", "budget_tokens": 256},
                "reasoning_effort": "high",
            }
            assert evidence["request_reasoning_present"] is True
            assert evidence["request_reasoning_item_count"] == 1
            assert evidence["request_reasoning_chars"] == len(request_secret)
            assert evidence["request_reasoning_sha256"] == _sha32(request_secret)
            assert evidence["request_reasoning_dropped_in_translation"] == 0
            assert evidence["response_reasoning_present"] is True
            assert evidence["response_reasoning_chars"] == len(response_secret)
            assert evidence["response_reasoning_sha256"] == _sha32(
                response_secret
            )
            log_text = log_path.read_text(encoding="utf-8")
            assert request_secret not in log_text
            assert response_secret not in log_text
        finally:
            handle.close()

    stream_part_1 = "CHAT_STREAM_R1"
    stream_part_2 = "CHAT_STREAM_R2"
    events = [
        'data: {"id":"chatcmpl-chat-stream","object":"chat.completion.chunk",'
        '"created":1,"model":"deepseek-reasoner","choices":[{"index":0,'
        '"delta":{"role":"assistant","reasoning_content":"' + stream_part_1 + '"},'
        '"finish_reason":null}]}\n\n',
        'data: {"id":"chatcmpl-chat-stream","object":"chat.completion.chunk",'
        '"created":1,"model":"deepseek-reasoner","choices":[{"index":0,'
        '"delta":{"reasoning_content":"' + stream_part_2 + '"},'
        '"finish_reason":null}]}\n\n',
        'data: {"id":"chatcmpl-chat-stream","object":"chat.completion.chunk",'
        '"created":1,"model":"deepseek-reasoner","choices":[{"index":0,'
        '"delta":{"tool_calls":[{"index":0,"id":"call_s1","type":"function",'
        '"function":{"name":"f","arguments":"{}"}}]},"finish_reason":null}]}\n\n',
        'data: {"id":"chatcmpl-chat-stream","object":"chat.completion.chunk",'
        '"created":1,"model":"deepseek-reasoner","choices":[{"index":0,'
        '"delta":{"tool_calls":[{"index":1,"id":"call_s2","type":"function",'
        '"function":{"name":"f","arguments":"{}"}}]},"finish_reason":"tool_calls"}]}\n\n',
        'data: {"id":"chatcmpl-chat-stream","choices":[],"usage":{'
        '"prompt_tokens":20,"completion_tokens":6,"total_tokens":26,'
        '"prompt_cache_hit_tokens":5,"prompt_cache_miss_tokens":15}}\n\n',
        "data: [DONE]\n\n",
    ]
    with _FakeDeepSeekServer(_respond_sse_events(events)) as upstream:
        handle, log_path = _start_gateway(
            tmp_path / "chat_stream", upstream.base_url
        )
        try:
            payload = dict(request_payload, stream=True)
            status, _, _ = _post_json(
                f"{handle.openai_base_url}/chat/completions", payload
            )
            assert status == 200
            terminal = _read_rows(log_path)[1]
            assert terminal["status"] == "completed"
            assert terminal["upstream_response_id"] == "chatcmpl-chat-stream"
            batch = terminal["response_call_batch"]
            assert batch["decision_batch_id"] == "chatcmpl-chat-stream"
            assert batch["emitted_tool_call_ids"] == ["call_s1", "call_s2"]
            assert batch["observed_tool_result_call_ids"] == [
                "call_obs_1",
                "call_obs_2",
            ]
            evidence = terminal["reasoning_evidence"]
            combined = stream_part_1 + stream_part_2
            assert evidence["response_reasoning_present"] is True
            assert evidence["response_reasoning_chars"] == len(combined)
            assert evidence["response_reasoning_sha256"] == _sha32(combined)
            log_text = log_path.read_text(encoding="utf-8")
            assert request_secret not in log_text
            assert stream_part_1 not in log_text
            assert stream_part_2 not in log_text
        finally:
            handle.close()


def test_responses_json_and_streaming_reasoning_and_batch(tmp_path: Path) -> None:
    request_secret = "RESP_REQUEST_SECRET"
    request_input: list[dict[str, Any]] = [
        {"type": "message", "role": "user", "content": "go"},
        {
            "type": "reasoning",
            "id": "rs_1",
            "summary": [{"type": "summary_text", "text": request_secret}],
        },
        {
            "type": "function_call",
            "call_id": "call_obs_real",
            "name": "read",
            "arguments": "{}",
        },
        {
            "type": "function_call_output",
            "call_id": "call_obs_real",
            "output": "r1",
        },
        {
            "type": "function_call",
            "call_id": "call_synth_missing",
            "name": "read",
            "arguments": "{}",
        },
    ]
    response_secret = "RESP_RESPONSE_REASONING"
    chat_completion = {
        "id": "chatcmpl-resp-json",
        "object": "chat.completion",
        "model": "deepseek-chat",
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": "ok",
                    "reasoning_content": response_secret,
                    "tool_calls": [
                        {
                            "id": "call_resp_out_1",
                            "type": "function",
                            "function": {"name": "read", "arguments": "{}"},
                        },
                        {
                            "id": "call_resp_out_2",
                            "type": "function",
                            "function": {"name": "read", "arguments": "{}"},
                        },
                    ],
                },
                "finish_reason": "tool_calls",
            }
        ],
        "usage": {
            "prompt_tokens": 30,
            "completion_tokens": 8,
            "total_tokens": 38,
            "prompt_cache_hit_tokens": 10,
            "prompt_cache_miss_tokens": 20,
        },
    }
    with _FakeDeepSeekServer(_respond_json(200, chat_completion)) as upstream:
        handle, log_path = _start_gateway(tmp_path, upstream.base_url)
        try:
            status, _, body = _post_json(
                f"{handle.openai_base_url}/responses",
                {
                    "model": "deepseek-flash",
                    "stream": False,
                    "reasoning": {"effort": "high", "summary": "auto"},
                    "input": request_input,
                },
            )
            assert status == 200, body
            terminal = _read_rows(log_path)[1]
            assert terminal["status"] == "completed"
            assert terminal["upstream_response_id"] == "chatcmpl-resp-json"
            batch = terminal["response_call_batch"]
            assert batch["upstream_response_id"] == "chatcmpl-resp-json"
            assert batch["decision_batch_id"] == "chatcmpl-resp-json"
            assert batch["emitted_tool_call_ids"] == [
                "call_resp_out_1",
                "call_resp_out_2",
            ]
            assert batch["observed_tool_result_call_ids"] == ["call_obs_real"]
            assert terminal["has_synthesized_empty_tool_result"] is True
            assert terminal["synthesized_missing_tool_call_ids"] == [
                "call_synth_missing"
            ]
            evidence = terminal["reasoning_evidence"]
            assert evidence["thinking_config"] == {
                "reasoning": {"effort": "high", "summary": "auto"}
            }
            assert evidence["request_reasoning_present"] is True
            assert evidence["request_reasoning_item_count"] == 1
            assert evidence["request_reasoning_chars"] == len(request_secret)
            assert evidence["request_reasoning_sha256"] == _sha32(request_secret)
            assert evidence["request_reasoning_dropped_in_translation"] == 1
            assert evidence["response_reasoning_present"] is True
            assert evidence["response_reasoning_chars"] == len(response_secret)
            assert evidence["response_reasoning_sha256"] == _sha32(
                response_secret
            )
            log_text = log_path.read_text(encoding="utf-8")
            assert request_secret not in log_text
            assert response_secret not in log_text
        finally:
            handle.close()

    stream_part_1 = "RESP_STREAM_R1"
    stream_part_2 = "RESP_STREAM_R2"
    chat_events = [
        'data: {"id":"chatcmpl-resp-stream","model":"deepseek-chat",'
        '"choices":[{"index":0,"delta":{"role":"assistant",'
        '"reasoning_content":"' + stream_part_1 + '"}}]}\n\n',
        'data: {"id":"chatcmpl-resp-stream","model":"deepseek-chat",'
        '"choices":[{"index":0,"delta":{"reasoning_content":"'
        + stream_part_2 + '"}}]}\n\n',
        'data: {"id":"chatcmpl-resp-stream","model":"deepseek-chat",'
        '"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,'
        '"id":"call_rs1","type":"function","function":{"name":"read",'
        '"arguments":"{}"}}]}}]}\n\n',
        'data: {"id":"chatcmpl-resp-stream","model":"deepseek-chat",'
        '"choices":[{"index":0,"delta":{"tool_calls":[{"index":1,'
        '"id":"call_rs2","type":"function","function":{"name":"read",'
        '"arguments":"{}"}}]},"finish_reason":"tool_calls"}]}\n\n',
        'data: {"id":"chatcmpl-resp-stream","choices":[],"usage":{'
        '"prompt_tokens":40,"completion_tokens":10,"total_tokens":50,'
        '"prompt_cache_hit_tokens":15,"prompt_cache_miss_tokens":25}}\n\n',
        "data: [DONE]\n\n",
    ]
    stream_input = [
        {"type": "message", "role": "user", "content": "go"},
        {
            "type": "function_call",
            "call_id": "call_obs_stream",
            "name": "read",
            "arguments": "{}",
        },
        {
            "type": "function_call_output",
            "call_id": "call_obs_stream",
            "output": "r",
        },
        {
            "type": "function_call",
            "call_id": "call_synth_stream",
            "name": "read",
            "arguments": "{}",
        },
    ]
    with _FakeDeepSeekServer(_respond_sse_events(chat_events)) as upstream:
        handle, log_path = _start_gateway(
            tmp_path / "responses_stream", upstream.base_url
        )
        try:
            status, _, body = _post_json(
                f"{handle.openai_base_url}/responses",
                {
                    "model": "deepseek-flash",
                    "stream": True,
                    "input": stream_input,
                },
            )
            assert status == 200
            assert "response.completed" in body.decode("utf-8")
            terminal = _read_rows(log_path)[1]
            assert terminal["status"] == "completed"
            assert terminal["upstream_response_id"] == "chatcmpl-resp-stream"
            batch = terminal["response_call_batch"]
            assert batch["decision_batch_id"] == "chatcmpl-resp-stream"
            assert batch["emitted_tool_call_ids"] == ["call_rs1", "call_rs2"]
            assert batch["observed_tool_result_call_ids"] == [
                "call_obs_stream"
            ]
            assert terminal["has_synthesized_empty_tool_result"] is True
            assert terminal["synthesized_missing_tool_call_ids"] == [
                "call_synth_stream"
            ]
            evidence = terminal["reasoning_evidence"]
            combined = stream_part_1 + stream_part_2
            assert evidence["response_reasoning_present"] is True
            assert evidence["response_reasoning_chars"] == len(combined)
            assert evidence["response_reasoning_sha256"] == _sha32(combined)
            log_text = log_path.read_text(encoding="utf-8")
            assert stream_part_1 not in log_text
            assert stream_part_2 not in log_text
        finally:
            handle.close()


def test_upstream_failures_never_fabricate_response_ids_or_batch(
    tmp_path: Path,
) -> None:
    error_body = json.dumps(
        {
            "id": "fabricated-looking-error-id",
            "error": {"message": "bad gateway", "type": "server_error"},
        }
    ).encode("utf-8")
    with _FakeDeepSeekServer(
        _respond_sse_bytes(error_body, status=502, content_type="application/json")
    ) as upstream:
        handle, log_path = _start_gateway(
            tmp_path / "http502", upstream.base_url
        )
        try:
            status, _, _ = _post_json(
                f"{handle.openai_base_url}/chat/completions",
                {
                    "model": "deepseek-chat",
                    "messages": [
                        {"role": "user", "content": "hi"},
                        {"role": "tool", "tool_call_id": "call_obs", "content": "r"},
                    ],
                },
            )
            assert status == 502
            terminal = _read_rows(log_path)[1]
            assert terminal["status"] == "error"
            assert terminal["http_status"] == 502
            assert terminal["upstream_response_id"] is None
            batch = terminal["response_call_batch"]
            assert batch["upstream_response_id"] is None
            assert batch["decision_batch_id"] is None
            assert batch["emitted_tool_call_ids"] == []
            assert batch["observed_tool_result_call_ids"] == ["call_obs"]
        finally:
            handle.close()

    closed_upstream = _FakeDeepSeekServer(_respond_json(200, {}))
    closed_url = closed_upstream.base_url
    closed_upstream.close()
    handle, log_path = _start_gateway(tmp_path / "conn_error", closed_url)
    try:
        status, _, _ = _post_json(
            f"{handle.openai_base_url}/chat/completions",
            {
                "model": "deepseek-chat",
                "messages": [{"role": "user", "content": "hi"}],
            },
        )
        assert status == 502
        terminal = _read_rows(log_path)[1]
        assert terminal["status"] == "error"
        assert terminal["http_status"] == 502
        assert terminal["upstream_response_id"] is None
        batch = terminal["response_call_batch"]
        assert batch["upstream_response_id"] is None
        assert batch["decision_batch_id"] is None
    finally:
        handle.close()

    sse_error_events = [
        'event: message_start\n'
        'data: {"type":"message_start","message":{"id":"msg_partial_id",'
        '"type":"message","role":"assistant","model":"deepseek-flash","content":[]}}\n\n',
        'event: error\n'
        'data: {"type":"error","error":{"type":"server_error","message":"boom"}}\n\n',
    ]
    with _FakeDeepSeekServer(_respond_sse_events(sse_error_events)) as upstream:
        handle, log_path = _start_gateway(
            tmp_path / "sse_error", upstream.base_url
        )
        try:
            status, _, _ = _post_json(
                f"{handle.anthropic_base_url}/v1/messages",
                {
                    "model": "deepseek-flash",
                    "max_tokens": 16,
                    "stream": True,
                    "messages": [{"role": "user", "content": "hi"}],
                },
            )
            assert status == 200
            terminal = _read_rows(log_path)[1]
            assert terminal["status"] == "error"
            assert terminal["upstream_response_id"] is None
            batch = terminal["response_call_batch"]
            assert batch["upstream_response_id"] is None
            assert batch["decision_batch_id"] is None
        finally:
            handle.close()


def test_on_upstream_evidence_callback_receives_committed_row(
    tmp_path: Path,
) -> None:
    chat_completion = {
        "id": "chatcmpl-cb",
        "object": "chat.completion",
        "model": "deepseek-chat",
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": "ok",
                    "reasoning_content": "CB_REASONING",
                    "tool_calls": [
                        {
                            "id": "call_cb",
                            "type": "function",
                            "function": {"name": "f", "arguments": "{}"},
                        }
                    ],
                },
                "finish_reason": "tool_calls",
            }
        ],
        "usage": {
            "prompt_tokens": 10,
            "completion_tokens": 4,
            "total_tokens": 14,
            "prompt_cache_hit_tokens": 2,
            "prompt_cache_miss_tokens": 8,
        },
    }
    captured: list[dict[str, Any]] = []
    with _FakeDeepSeekServer(_respond_json(200, chat_completion)) as upstream:
        handle, log_path = _start_gateway(
            tmp_path,
            upstream.base_url,
            on_upstream_evidence=captured.append,
        )
        try:
            status, _, _ = _post_json(
                f"{handle.openai_base_url}/chat/completions",
                {
                    "model": "deepseek-chat",
                    "messages": [
                        {"role": "user", "content": "hi"},
                        {"role": "tool", "tool_call_id": "call_obs", "content": "r"},
                    ],
                },
            )
            assert status == 200
            assert len(captured) == 1
            evidence = captured[0]
            assert evidence["upstream_response_id"] == "chatcmpl-cb"
            assert evidence["response_call_batch"]["decision_batch_id"] == (
                "chatcmpl-cb"
            )
            assert evidence["response_call_batch"]["emitted_tool_call_ids"] == [
                "call_cb"
            ]
            assert evidence["response_call_batch"][
                "observed_tool_result_call_ids"
            ] == ["call_obs"]
            assert evidence["reasoning_evidence"][
                "response_reasoning_present"
            ] is True
            terminal = _read_rows(log_path)[1]
            assert evidence == terminal
        finally:
            handle.close()


def test_raising_on_upstream_evidence_callback_does_not_break_proxy(
    tmp_path: Path,
) -> None:
    chat_completion = {
        "id": "chatcmpl-raise",
        "object": "chat.completion",
        "model": "deepseek-chat",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "still ok"},
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": 10,
            "completion_tokens": 4,
            "total_tokens": 14,
            "prompt_cache_hit_tokens": 2,
            "prompt_cache_miss_tokens": 8,
        },
    }
    calls: list[dict[str, Any]] = []

    def raising_callback(row: dict[str, Any]) -> None:
        calls.append(row)
        raise RuntimeError("evidence callback boom")

    with _FakeDeepSeekServer(_respond_json(200, chat_completion)) as upstream:
        handle, log_path = _start_gateway(
            tmp_path,
            upstream.base_url,
            on_upstream_evidence=raising_callback,
        )
        try:
            status, _, body = _post_json(
                f"{handle.openai_base_url}/chat/completions",
                {
                    "model": "deepseek-chat",
                    "messages": [{"role": "user", "content": "hi"}],
                },
            )
            assert status == 200
            assert (
                json.loads(body.decode("utf-8"))["choices"][0]["message"][
                    "content"
                ]
                == "still ok"
            )
            assert len(calls) == 1
            terminal = _read_rows(log_path)[1]
            assert terminal["status"] == "completed"
            assert terminal["upstream_response_id"] == "chatcmpl-raise"
        finally:
            handle.close()


# ---------------------------------------------------------------------------
# 9. P0-06 / P0-07 / P0-08 gateway security + attribution regressions
# ---------------------------------------------------------------------------


def test_p0_06_no_plaintext_thinking_or_error_body_or_raw_usage_strings_logged(
    tmp_path: Path,
) -> None:
    usage_payload = {
        "id": "chatcmpl-sec",
        "object": "chat.completion",
        "model": "deepseek-chat",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "ok"},
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": 12,
            "completion_tokens": 3,
            "total_tokens": 15,
            "prompt_cache_hit_tokens": 2,
            "prompt_cache_miss_tokens": 10,
            "debug_reasoning": "SECRET_USAGE_TEXT",
        },
    }
    with _FakeDeepSeekServer(_respond_json(200, usage_payload)) as upstream:
        handle, log_path = _start_gateway(tmp_path / "summary", upstream.base_url)
        try:
            status, _, body = _post_json(
                f"{handle.openai_base_url}/responses",
                {
                    "model": "deepseek-flash",
                    "stream": False,
                    "reasoning": {
                        "effort": "high",
                        "summary": "SECRET_CHAIN_OF_THOUGHT",
                    },
                    "input": "hi",
                },
            )
            assert status == 200, body
            log_text = log_path.read_text(encoding="utf-8")
            assert "SECRET_CHAIN_OF_THOUGHT" not in log_text
            assert "SECRET_USAGE_TEXT" not in log_text
            terminal = _read_rows(log_path)[1]
            assert terminal["status"] == "completed"
            assert terminal["raw_usage"]["prompt_tokens"] == 12
            assert terminal["raw_usage"]["completion_tokens"] == 3
            assert "debug_reasoning" not in terminal["raw_usage"]
            thinking_config = terminal["reasoning_evidence"]["thinking_config"]
            assert thinking_config == {
                "reasoning": {"effort": "high", "summary": "<redacted_non_enum>"}
            }
        finally:
            handle.close()

    error_body = json.dumps(
        {
            "error": {
                "type": "server_error",
                "message": "SECRET_THINKING_BLOB",
            }
        }
    ).encode("utf-8")
    with _FakeDeepSeekServer(
        _respond_sse_bytes(error_body, status=500, content_type="application/json")
    ) as upstream:
        handle, log_path = _start_gateway(tmp_path / "http500", upstream.base_url)
        try:
            status, _, body = _post_json(
                f"{handle.openai_base_url}/chat/completions",
                {
                    "model": "deepseek-chat",
                    "messages": [{"role": "user", "content": "hi"}],
                },
            )
            assert status == 500
            assert body == error_body
            log_text = log_path.read_text(encoding="utf-8")
            assert "SECRET_THINKING_BLOB" not in log_text
            terminal = _read_rows(log_path)[1]
            assert terminal["status"] == "error"
            assert "SECRET_THINKING_BLOB" not in terminal["error_message"]
            assert "server_error" in terminal["error_message"]
        finally:
            handle.close()

    sse_error_body = (
        'data: {"id":"chatcmpl-sse-err","model":"deepseek-chat",'
        '"error":{"type":"server_error","message":"SECRET_SSE_TEXT"}}\n\n'
    ).encode("utf-8")
    with _FakeDeepSeekServer(_respond_sse_bytes(sse_error_body)) as upstream:
        handle, log_path = _start_gateway(tmp_path / "sse", upstream.base_url)
        try:
            status, _, body = _post_json(
                f"{handle.openai_base_url}/chat/completions",
                {
                    "model": "deepseek-chat",
                    "stream": True,
                    "messages": [{"role": "user", "content": "hi"}],
                },
            )
            assert status == 200
            assert body == sse_error_body
            log_text = log_path.read_text(encoding="utf-8")
            assert "SECRET_SSE_TEXT" not in log_text
            terminal = _read_rows(log_path)[1]
            assert terminal["status"] == "error"
            assert "SECRET_SSE_TEXT" not in terminal["error_message"]
            assert "server_error" in terminal["error_message"]
        finally:
            handle.close()


def test_p0_07_http_200_error_and_premature_sse_eof_never_mark_completed(
    tmp_path: Path,
) -> None:
    error_payload = {
        "id": "resp_err",
        "error": {"type": "server_error", "message": "boom"},
    }
    with _FakeDeepSeekServer(_respond_json(200, error_payload)) as upstream:
        handle, log_path = _start_gateway(tmp_path / "json_error", upstream.base_url)
        try:
            status, _, _ = _post_json(
                f"{handle.openai_base_url}/chat/completions",
                {
                    "model": "deepseek-chat",
                    "messages": [{"role": "user", "content": "hi"}],
                },
            )
            assert status == 200
            terminal = _read_rows(log_path)[1]
            assert terminal["status"] == "error"
            assert terminal["upstream_response_id"] is None
            batch = terminal["response_call_batch"]
            assert batch["upstream_response_id"] is None
            assert batch["decision_batch_id"] is None
        finally:
            handle.close()

    anthropic_events = [
        'event: message_start\n'
        'data: {"type":"message_start","message":{"id":"msg_premature",'
        '"type":"message","role":"assistant","model":"deepseek-flash",'
        '"content":[],"usage":{"input_tokens":5,"output_tokens":1}}}\n\n',
        'event: content_block_start\n'
        'data: {"type":"content_block_start","index":0,'
        '"content_block":{"type":"text","text":""}}\n\n',
    ]
    with _FakeDeepSeekServer(_respond_sse_events(anthropic_events)) as upstream:
        handle, log_path = _start_gateway(
            tmp_path / "anthropic_eof", upstream.base_url
        )
        try:
            status, _, _ = _post_json(
                f"{handle.anthropic_base_url}/v1/messages",
                {
                    "model": "deepseek-flash",
                    "max_tokens": 8,
                    "stream": True,
                    "messages": [{"role": "user", "content": "hi"}],
                },
            )
            assert status == 200
            terminal = _read_rows(log_path)[1]
            assert terminal["status"] == "error"
            assert terminal["upstream_response_id"] is None
            assert terminal["response_call_batch"]["decision_batch_id"] is None
        finally:
            handle.close()

    chat_events = [
        'data: {"id":"chatcmpl-premature","model":"deepseek-chat",'
        '"choices":[{"index":0,"delta":{"role":"assistant","content":"hi"},'
        '"finish_reason":null}]}\n\n',
    ]
    with _FakeDeepSeekServer(_respond_sse_events(chat_events)) as upstream:
        handle, log_path = _start_gateway(
            tmp_path / "chat_eof", upstream.base_url
        )
        try:
            status, _, _ = _post_json(
                f"{handle.openai_base_url}/chat/completions",
                {
                    "model": "deepseek-chat",
                    "stream": True,
                    "messages": [{"role": "user", "content": "hi"}],
                },
            )
            assert status == 200
            terminal = _read_rows(log_path)[1]
            assert terminal["status"] == "error"
            assert terminal["upstream_response_id"] is None
            batch = terminal["response_call_batch"]
            assert batch["upstream_response_id"] is None
            assert batch["decision_batch_id"] is None
        finally:
            handle.close()


def test_p0_07_multiple_response_ids_never_merge_tool_calls_into_first_batch(
    tmp_path: Path,
) -> None:
    chat_events = [
        'data: {"id":"r1","object":"chat.completion.chunk","created":1,'
        '"model":"deepseek-chat","choices":[{"index":0,"delta":{"tool_calls":['
        '{"index":0,"id":"c1","type":"function",'
        '"function":{"name":"f","arguments":"{}"}}]},"finish_reason":null}]}\n\n',
        'data: {"id":"r2","object":"chat.completion.chunk","created":1,'
        '"model":"deepseek-chat","choices":[{"index":0,"delta":{"tool_calls":['
        '{"index":0,"id":"c2","type":"function",'
        '"function":{"name":"f","arguments":"{}"}}]},"finish_reason":"tool_calls"}]}\n\n',
        "data: [DONE]\n\n",
    ]
    with _FakeDeepSeekServer(_respond_sse_events(chat_events)) as upstream:
        handle, log_path = _start_gateway(
            tmp_path / "multi_response", upstream.base_url
        )
        try:
            status, _, _ = _post_json(
                f"{handle.openai_base_url}/chat/completions",
                {
                    "model": "deepseek-chat",
                    "stream": True,
                    "messages": [{"role": "user", "content": "hi"}],
                },
            )
            assert status == 200
            terminal = _read_rows(log_path)[1]
            assert terminal["upstream_response_id"] is None
            batch = terminal["response_call_batch"]
            assert batch["upstream_response_id"] is None
            assert batch["decision_batch_id"] is None
            assert batch["response_batches"] == [
                {"upstream_response_id": "r1", "emitted_tool_call_ids": ["c1"]},
                {"upstream_response_id": "r2", "emitted_tool_call_ids": ["c2"]},
            ]
            assert all(
                not (
                    entry["upstream_response_id"] == "r1"
                    and "c2" in entry["emitted_tool_call_ids"]
                )
                for entry in batch["response_batches"]
            )
        finally:
            handle.close()


def test_p0_08_anthropic_tool_result_observer_does_not_fire_on_upstream_failure(
    tmp_path: Path,
) -> None:
    request_payload = {
        "model": "deepseek-flash",
        "max_tokens": 32,
        "stream": False,
        "messages": [
            {"role": "user", "content": "hi"},
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "tool_use",
                        "id": "toolu_a",
                        "name": "Read",
                        "input": {},
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "toolu_a",
                        "content": "a",
                    },
                    {
                        "type": "tool_result",
                        "tool_use_id": "toolu_b",
                        "content": "b",
                    },
                ],
            },
        ],
    }
    observed_500: list[str] = []
    with _FakeDeepSeekServer(_respond_json(500, {"error": "boom"})) as upstream:
        handle, log_path = _start_gateway(
            tmp_path / "observer_500",
            upstream.base_url,
            on_anthropic_tool_result_observed=observed_500.append,
        )
        try:
            status, _, _ = _post_json(
                f"{handle.anthropic_base_url}/v1/messages", request_payload
            )
            assert status == 500
            assert observed_500 == []
            assert _read_rows(log_path)[1]["status"] == "error"
        finally:
            handle.close()

    observed_conn: list[str] = []
    closed_upstream = _FakeDeepSeekServer(_respond_json(200, {}))
    closed_url = closed_upstream.base_url
    closed_upstream.close()
    handle, log_path = _start_gateway(
        tmp_path / "observer_conn",
        closed_url,
        on_anthropic_tool_result_observed=observed_conn.append,
    )
    try:
        status, _, _ = _post_json(
            f"{handle.anthropic_base_url}/v1/messages", request_payload
        )
        assert status == 502
        assert observed_conn == []
        assert _read_rows(log_path)[1]["status"] == "error"
    finally:
        handle.close()

    observed_200: list[str] = []
    ok_payload = {
        "id": "msg_observer_ok",
        "type": "message",
        "role": "assistant",
        "model": "deepseek-flash",
        "content": [{"type": "text", "text": "ok"}],
        "stop_reason": "end_turn",
        "usage": {"input_tokens": 9, "output_tokens": 2},
    }
    with _FakeDeepSeekServer(_respond_json(200, ok_payload)) as upstream:
        handle, log_path = _start_gateway(
            tmp_path / "observer_200",
            upstream.base_url,
            on_anthropic_tool_result_observed=observed_200.append,
        )
        try:
            status, _, _ = _post_json(
                f"{handle.anthropic_base_url}/v1/messages", request_payload
            )
            assert status == 200
            assert observed_200 == ["toolu_a", "toolu_b"]
            assert _read_rows(log_path)[1]["status"] == "completed"
        finally:
            handle.close()


def test_p0_06_allowlist_drops_unknown_usage_keys_and_secret_error_tokens(
    tmp_path: Path,
) -> None:
    usage_payload = {
        "id": "chatcmpl-allowlist",
        "object": "chat.completion",
        "model": "deepseek-chat",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "ok"},
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": 10,
            "completion_tokens": 2,
            "total_tokens": 12,
            "SECRET_USAGE": 1,
            "debug_reasoning": "SECRET_REASONING_TEXT",
        },
    }
    with _FakeDeepSeekServer(_respond_json(200, usage_payload)) as upstream:
        handle, log_path = _start_gateway(tmp_path / "usage", upstream.base_url)
        try:
            status, _, _ = _post_json(
                f"{handle.openai_base_url}/chat/completions",
                {
                    "model": "deepseek-chat",
                    "messages": [{"role": "user", "content": "hi"}],
                },
            )
            assert status == 200
            log_text = log_path.read_text(encoding="utf-8")
            assert "SECRET_USAGE" not in log_text
            assert "SECRET_REASONING_TEXT" not in log_text
            terminal = _read_rows(log_path)[1]
            assert terminal["status"] == "completed"
            assert terminal["raw_usage"]["prompt_tokens"] == 10
            assert terminal["raw_usage"]["completion_tokens"] == 2
            assert terminal["raw_usage"]["total_tokens"] == 12
            assert "SECRET_USAGE" not in terminal["raw_usage"]
            assert "debug_reasoning" not in terminal["raw_usage"]
        finally:
            handle.close()

    error_body = json.dumps(
        {"error": {"code": "SECRET_ERROR", "message": "oops"}}
    ).encode("utf-8")
    with _FakeDeepSeekServer(
        _respond_sse_bytes(error_body, status=500, content_type="application/json")
    ) as upstream:
        handle, log_path = _start_gateway(tmp_path / "http500", upstream.base_url)
        try:
            status, _, body = _post_json(
                f"{handle.openai_base_url}/chat/completions",
                {
                    "model": "deepseek-chat",
                    "messages": [{"role": "user", "content": "hi"}],
                },
            )
            assert status == 500
            assert body == error_body
            log_text = log_path.read_text(encoding="utf-8")
            assert "SECRET_ERROR" not in log_text
            terminal = _read_rows(log_path)[1]
            assert terminal["status"] == "error"
            assert "unknown_error" in terminal["error_message"]
        finally:
            handle.close()

    sse_error_body = (
        'data: {"id":"chatcmpl-secret-sse","model":"deepseek-chat",'
        '"error":{"type":"PRIVATE_SSE_TOKEN","message":"oops"}}\n\n'
    ).encode("utf-8")
    with _FakeDeepSeekServer(_respond_sse_bytes(sse_error_body)) as upstream:
        handle, log_path = _start_gateway(tmp_path / "sse_error", upstream.base_url)
        try:
            status, _, body = _post_json(
                f"{handle.openai_base_url}/chat/completions",
                {
                    "model": "deepseek-chat",
                    "stream": True,
                    "messages": [{"role": "user", "content": "hi"}],
                },
            )
            assert status == 200
            assert body == sse_error_body
            log_text = log_path.read_text(encoding="utf-8")
            assert "PRIVATE_SSE_TOKEN" not in log_text
            terminal = _read_rows(log_path)[1]
            assert terminal["status"] == "error"
            assert "unknown_error" in terminal["error_message"]
        finally:
            handle.close()


def test_p0_07_string_error_empty_sse_error_and_responses_premature_eof(
    tmp_path: Path,
) -> None:
    string_error_payload = {"id": "r1", "error": "bad"}
    with _FakeDeepSeekServer(_respond_json(200, string_error_payload)) as upstream:
        handle, log_path = _start_gateway(tmp_path / "string_error", upstream.base_url)
        try:
            status, _, body = _post_json(
                f"{handle.openai_base_url}/chat/completions",
                {
                    "model": "deepseek-chat",
                    "messages": [{"role": "user", "content": "hi"}],
                },
            )
            assert status == 200
            assert json.loads(body.decode("utf-8")) == string_error_payload
            terminal = _read_rows(log_path)[1]
            assert terminal["status"] == "error"
            assert terminal["upstream_response_id"] is None
            assert terminal["response_call_batch"]["decision_batch_id"] is None
        finally:
            handle.close()

    empty_sse_error = (
        'data: {"id":"r2","error":{"message":""}}\n\n'
        "data: [DONE]\n\n"
    ).encode("utf-8")
    with _FakeDeepSeekServer(_respond_sse_bytes(empty_sse_error)) as upstream:
        handle, log_path = _start_gateway(
            tmp_path / "empty_sse_error", upstream.base_url
        )
        try:
            status, _, body = _post_json(
                f"{handle.openai_base_url}/chat/completions",
                {
                    "model": "deepseek-chat",
                    "stream": True,
                    "messages": [{"role": "user", "content": "hi"}],
                },
            )
            assert status == 200
            assert body == empty_sse_error
            terminal = _read_rows(log_path)[1]
            assert terminal["status"] == "error"
            assert terminal["upstream_response_id"] is None
            assert terminal["response_call_batch"]["decision_batch_id"] is None
        finally:
            handle.close()

    responses_events = [
        'data: {"id":"c-resp-eof","model":"deepseek-chat","choices":[{"index":0,'
        '"delta":{"role":"assistant","content":"partial"},'
        '"finish_reason":null}]}\n\n',
    ]
    with _FakeDeepSeekServer(_respond_sse_events(responses_events)) as upstream:
        handle, log_path = _start_gateway(
            tmp_path / "responses_eof", upstream.base_url
        )
        try:
            status, _, body = _post_json(
                f"{handle.openai_base_url}/responses",
                {"model": "deepseek-flash", "input": "hi", "stream": True},
            )
            assert status == 200
            assert b"response.completed" not in body
            assert b"response.failed" in body
            terminal = _read_rows(log_path)[1]
            assert terminal["status"] == "error"
            assert terminal["upstream_response_id"] is None
            assert terminal["response_call_batch"]["decision_batch_id"] is None
        finally:
            handle.close()


def test_p0_08_anthropic_http_200_error_and_sse_eof_never_fire_tool_result_observer(
    tmp_path: Path,
) -> None:
    def request_payload(stream: bool) -> dict[str, Any]:
        return {
            "model": "deepseek-flash",
            "max_tokens": 32,
            "stream": stream,
            "messages": [
                {"role": "user", "content": "hi"},
                {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "tool_use",
                            "id": "toolu_a",
                            "name": "Read",
                            "input": {},
                        }
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "toolu_a",
                            "content": "a",
                        },
                        {
                            "type": "tool_result",
                            "tool_use_id": "toolu_b",
                            "content": "b",
                        },
                    ],
                },
            ],
        }

    error_payload = {
        "type": "error",
        "error": {"type": "invalid_request_error", "message": "bad"},
    }
    observed_http200: list[str] = []
    with _FakeDeepSeekServer(_respond_json(200, error_payload)) as upstream:
        handle, log_path = _start_gateway(
            tmp_path / "observer_http200_error",
            upstream.base_url,
            on_anthropic_tool_result_observed=observed_http200.append,
        )
        try:
            status, _, body = _post_json(
                f"{handle.anthropic_base_url}/v1/messages",
                request_payload(stream=False),
            )
            assert status == 200
            assert json.loads(body.decode("utf-8")) == error_payload
            assert observed_http200 == []
            assert _read_rows(log_path)[1]["status"] == "error"
        finally:
            handle.close()

    start_event = (
        'event: message_start\n'
        'data: {"type":"message_start","message":{"id":"msg_sse_premature",'
        '"type":"message","role":"assistant","model":"deepseek-flash",'
        '"content":[],"usage":{"input_tokens":5,"output_tokens":1}}}\n\n'
    )
    observed_eof: list[str] = []
    with _FakeDeepSeekServer(_respond_sse_events([start_event])) as upstream:
        handle, log_path = _start_gateway(
            tmp_path / "observer_sse_eof",
            upstream.base_url,
            on_anthropic_tool_result_observed=observed_eof.append,
        )
        try:
            status, _, _ = _post_json(
                f"{handle.anthropic_base_url}/v1/messages",
                request_payload(stream=True),
            )
            assert status == 200
            assert observed_eof == []
            assert _read_rows(log_path)[1]["status"] == "error"
        finally:
            handle.close()

    stop_event = 'event: message_stop\ndata: {"type":"message_stop"}\n\n'
    observed_ok: list[str] = []
    with _FakeDeepSeekServer(_respond_sse_events([start_event, stop_event])) as upstream:
        handle, log_path = _start_gateway(
            tmp_path / "observer_sse_ok",
            upstream.base_url,
            on_anthropic_tool_result_observed=observed_ok.append,
        )
        try:
            status, _, _ = _post_json(
                f"{handle.anthropic_base_url}/v1/messages",
                request_payload(stream=True),
            )
            assert status == 200
            assert observed_ok == ["toolu_a", "toolu_b"]
            assert _read_rows(log_path)[1]["status"] == "completed"
        finally:
            handle.close()


def test_p0_07_sse_event_error_empty_message_followed_by_done_is_error_in_chat_and_responses(
    tmp_path: Path,
) -> None:
    sse_body = (
        "event: error\n"
        'data: {"type":"error","message":""}\n\n'
        "data: [DONE]\n\n"
    ).encode("utf-8")
    with _FakeDeepSeekServer(_respond_sse_bytes(sse_body)) as upstream:
        handle, log_path = _start_gateway(tmp_path / "chat", upstream.base_url)
        try:
            status, _, body = _post_json(
                f"{handle.openai_base_url}/chat/completions",
                {
                    "model": "deepseek-chat",
                    "stream": True,
                    "messages": [{"role": "user", "content": "hi"}],
                },
            )
            assert status == 200
            assert body == sse_body
            terminal = _read_rows(log_path)[1]
            assert terminal["status"] == "error"
            assert terminal["upstream_response_id"] is None
            batch = terminal["response_call_batch"]
            assert batch["upstream_response_id"] is None
            assert batch["decision_batch_id"] is None
        finally:
            handle.close()

    with _FakeDeepSeekServer(_respond_sse_bytes(sse_body)) as upstream:
        handle, log_path = _start_gateway(
            tmp_path / "responses", upstream.base_url
        )
        try:
            status, _, body = _post_json(
                f"{handle.openai_base_url}/responses",
                {"model": "deepseek-flash", "input": "hi", "stream": True},
            )
            assert status == 200
            assert b"response.completed" not in body
            assert b"response.failed" in body
            terminal = _read_rows(log_path)[1]
            assert terminal["status"] == "error"
            assert terminal["upstream_response_id"] is None
            batch = terminal["response_call_batch"]
            assert batch["upstream_response_id"] is None
            assert batch["decision_batch_id"] is None
        finally:
            handle.close()


def test_p0_07_non_streaming_responses_error_payload_never_returns_completed(
    tmp_path: Path,
) -> None:
    with _FakeDeepSeekServer(_respond_json(200, {"error": "bad"})) as upstream:
        handle, log_path = _start_gateway(tmp_path, upstream.base_url)
        try:
            status, _, body = _post_json(
                f"{handle.openai_base_url}/responses",
                {"model": "deepseek-flash", "input": "hi", "stream": False},
            )
            assert status == 502, body
            returned = json.loads(body.decode("utf-8"))
            assert returned.get("status") != "completed"
            assert "error" in returned
            terminal = _read_rows(log_path)[1]
            assert terminal["host_protocol"] == "openai_responses"
            assert terminal["status"] == "error"
            assert terminal["upstream_response_id"] is None
            batch = terminal["response_call_batch"]
            assert batch["upstream_response_id"] is None
            assert batch["decision_batch_id"] is None
        finally:
            handle.close()


def test_p0_08a_anthropic_http_200_non_json_or_empty_object_never_fires_tool_result_visible(
    tmp_path: Path,
) -> None:
    request_payload = {
        "model": "deepseek-flash",
        "max_tokens": 32,
        "stream": False,
        "messages": [
            {"role": "user", "content": "hi"},
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "tool_use",
                        "id": "toolu_a",
                        "name": "Read",
                        "input": {},
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "toolu_a",
                        "content": "a",
                    },
                    {
                        "type": "tool_result",
                        "tool_use_id": "toolu_b",
                        "content": "b",
                    },
                ],
            },
        ],
    }

    observed_non_json: list[str] = []
    with _FakeDeepSeekServer(
        _respond_sse_bytes(b"not-json", content_type="application/json")
    ) as upstream:
        handle, log_path = _start_gateway(
            tmp_path / "non_json",
            upstream.base_url,
            on_anthropic_tool_result_observed=observed_non_json.append,
        )
        try:
            status, _, body = _post_json(
                f"{handle.anthropic_base_url}/v1/messages", request_payload
            )
            assert status == 200
            assert body == b"not-json"
            assert observed_non_json == []
            assert _read_rows(log_path)[1]["status"] == "error"
        finally:
            handle.close()

    observed_empty: list[str] = []
    with _FakeDeepSeekServer(_respond_json(200, {})) as upstream:
        handle, log_path = _start_gateway(
            tmp_path / "empty_object",
            upstream.base_url,
            on_anthropic_tool_result_observed=observed_empty.append,
        )
        try:
            status, _, _ = _post_json(
                f"{handle.anthropic_base_url}/v1/messages", request_payload
            )
            assert status == 200
            assert observed_empty == []
            assert _read_rows(log_path)[1]["status"] == "error"
        finally:
            handle.close()


def test_p0_08a_anthropic_sse_event_error_with_non_json_data_marks_error_and_blocks_visibility(
    tmp_path: Path,
) -> None:
    request_payload = {
        "model": "deepseek-flash",
        "max_tokens": 32,
        "stream": True,
        "messages": [
            {"role": "user", "content": "hi"},
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "tool_use",
                        "id": "toolu_a",
                        "name": "Read",
                        "input": {},
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "toolu_a",
                        "content": "a",
                    },
                    {
                        "type": "tool_result",
                        "tool_use_id": "toolu_b",
                        "content": "b",
                    },
                ],
            },
        ],
    }
    sse_body = (
        "event: message_start\n"
        'data: {"type":"message_start","message":{"id":"msg_err_nonjson",'
        '"type":"message","role":"assistant","model":"deepseek-flash",'
        '"content":[],"usage":{"input_tokens":5,"output_tokens":1}}}\n\n'
        "event: error\n"
        "data: bad-non-json\n\n"
        "event: message_stop\n"
        'data: {"type":"message_stop"}\n\n'
    ).encode("utf-8")
    observed: list[str] = []
    with _FakeDeepSeekServer(_respond_sse_bytes(sse_body)) as upstream:
        handle, log_path = _start_gateway(
            tmp_path,
            upstream.base_url,
            on_anthropic_tool_result_observed=observed.append,
        )
        try:
            status, _, body = _post_json(
                f"{handle.anthropic_base_url}/v1/messages", request_payload
            )
            assert status == 200
            assert body == sse_body
            assert observed == []
            terminal = _read_rows(log_path)[1]
            assert terminal["status"] == "error"
            assert terminal["upstream_response_id"] is None
        finally:
            handle.close()
