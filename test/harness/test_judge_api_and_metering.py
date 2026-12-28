from __future__ import annotations

import json
import socket
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError, replace
from email.message import Message
from email.utils import formatdate
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from urllib.error import HTTPError, URLError
from urllib.request import HTTPSHandler, ProxyHandler
from urllib.response import addinfourl

import pytest

from src.harness.user_plugin import judge_api
from src.harness.user_plugin.config import SemanticConfig
from src.harness.user_plugin.judge_api import (
    HttpApiJudgeBackend,
    create_custom_api_backend,
    create_host_env_api_backend,
)
from src.harness.user_plugin.judge_contracts import (
    CancellationToken,
    HostContext,
    JudgeBudget,
    JudgeRequest,
    JudgeResult,
    JudgeUsage,
    SemanticJudgeBackend,
)
from src.harness.user_plugin.judge_metering import JudgeMeter, compute_net_savings
from src.harness.user_plugin.telemetry import SessionLedgerStore

KEY = "test-fake-key-000"
OUTPUT = '{"verdict": "allow"}'
REQUEST = JudgeRequest(
    host="claude",
    purpose="request_kind",
    attempt_id="attempt-1",
    messages=(
        {"role": "system", "content": "Inspect this action."},
        {"role": "user", "content": "Example action"},
    ),
    json_schema={"type": "object"},
    budget=JudgeBudget(timeout_ms=750, max_output_tokens=128),
)


class Capture:
    def __init__(self, body):
        self.body = body
        self.requests = []
        self.timeouts = []

    def __call__(self, request, timeout):
        self.requests.append(request)
        self.timeouts.append(timeout)
        return json.dumps(self.body).encode("utf-8")

    @property
    def request(self):
        (request,) = self.requests
        return request

    @property
    def headers(self):
        return {name.lower(): value for name, value in self.request.header_items()}

    @property
    def payload(self):
        return json.loads(self.request.data)


def _infer(backend, request=REQUEST, **kwargs):
    return backend.infer(request, deadline=time.monotonic() + 2, **kwargs)


@pytest.mark.parametrize(
    "environ,model",
    [
        ({}, "claude-haiku-4-5-20251001"),
        ({"ANTHROPIC_DEFAULT_HAIKU_MODEL": "haiku-test"}, "haiku-test"),
    ],
)
def test_anthropic(environ, model):
    transport = Capture(
        {
            "content": [{"type": "text", "text": OUTPUT}],
            "usage": {
                "input_tokens": 100,
                "output_tokens": 20,
                "cache_read_input_tokens": 40,
                "cache_creation_input_tokens": 10,
            },
        }
    )
    backend = HttpApiJudgeBackend(
        "anthropic", model="haiku", api_key=KEY, host="claude", transport=transport, environ=environ
    )
    assert isinstance(backend, SemanticJudgeBackend)
    resolution = backend.resolve_model(HostContext("claude"))
    assert resolution.requested_alias == "haiku"
    assert resolution.resolved_model == model
    result = _infer(backend)
    assert transport.request.full_url == "https://api.anthropic.com/v1/messages"
    assert transport.request.get_method() == "POST"
    assert transport.headers["x-api-key"] == KEY
    assert transport.headers["anthropic-version"] == "2023-06-01"
    assert "authorization" not in transport.headers
    assert transport.payload["messages"] == [REQUEST.messages[1]]
    assert "Inspect this action." in transport.payload["system"]
    assert transport.payload["model"] == result.actual_model == model
    assert transport.payload["max_tokens"] == 128
    assert 0 < transport.timeouts[0] <= 0.75
    assert result.ok and result.parsed == {"verdict": "allow"}
    assert result.attempt_id == REQUEST.attempt_id
    assert result.usage == JudgeUsage(
        input_tokens=150, output_tokens=20, cache_read_tokens=40, cache_write_tokens=10
    )
    assert result.usage.total_tokens() == 170
    backend.close()


@pytest.mark.parametrize(
    "output",
    [
        {"output_text": OUTPUT},
        {"output": [{"type": "reasoning"}, {"content": [{"type": "output_text", "text": OUTPUT}]}]},
    ],
)
def test_openai_responses(output):
    transport = Capture(
        {
            **output,
            "model": "gpt-6-luna-2026-12-01",
            "usage": {
                "input_tokens": 100,
                "output_tokens": 25,
                "input_tokens_details": {"cached_tokens": 40},
                "output_tokens_details": {"reasoning_tokens": 15},
            },
        }
    )
    backend = HttpApiJudgeBackend(
        "openai_responses",
        base_url="https://openai.example/v1/",
        model="gpt-6-luna",
        api_key=KEY,
        transport=transport,
    )
    result = _infer(backend)
    assert result.ok and result.actual_model == "gpt-6-luna-2026-12-01"
    assert transport.request.full_url == "https://openai.example/v1/responses"
    assert transport.headers["authorization"] == f"Bearer {KEY}"
    assert transport.payload["input"][-2:] == list(REQUEST.messages)
    assert "JSON" in transport.payload["input"][0]["content"]
    assert transport.payload["store"] is False
    assert transport.payload["max_output_tokens"] == 128
    assert transport.payload["text"]["format"] == {"type": "json_object"}
    assert result.usage == JudgeUsage(
        input_tokens=100, output_tokens=25, cache_read_tokens=40, reasoning_tokens=15
    )


@pytest.mark.parametrize(
    "provider,base,model,usage,max_field,json_mode",
    [
        (
            "openai_chat",
            "https://api.openai.com",
            "gpt-4o-mini",
            {"prompt_tokens_details": {"cached_tokens": 50}},
            "max_completion_tokens",
            True,
        ),
        (
            "deepseek",
            "https://api.deepseek.com/v1",
            "deepseek-chat",
            {"prompt_cache_hit_tokens": 50, "prompt_cache_miss_tokens": 50},
            "max_tokens",
            True,
        ),
        (
            "openai_compatible",
            "https://compatible.example/v1/chat/completions",
            "compatible-model",
            {"prompt_tokens_details": {"cached_tokens": 50}},
            "max_tokens",
            False,
        ),
    ],
)
def test_chat_completions(provider, base, model, usage, max_field, json_mode):
    transport = Capture(
        {
            "choices": [{"message": {"content": OUTPUT}}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 30, **usage},
        }
    )
    backend = HttpApiJudgeBackend(
        provider, base_url=base, model=model, api_key=KEY, transport=transport
    )
    result = _infer(backend)
    assert result.ok and result.actual_model == model
    assert transport.request.full_url == base.split("/v1")[0] + "/v1/chat/completions"
    assert transport.headers["authorization"] == f"Bearer {KEY}"
    assert transport.payload["messages"][-2:] == list(REQUEST.messages)
    assert transport.payload["stream"] is False
    assert transport.payload[max_field] == 128
    assert transport.payload.get("response_format") == (
        {"type": "json_object"} if json_mode else None
    )
    assert result.usage == JudgeUsage(input_tokens=100, output_tokens=30, cache_read_tokens=50)


def test_gemini_native_and_compatible():
    transport = Capture(
        {
            "candidates": [
                {
                    "finishReason": "STOP",
                    "content": {
                        "parts": [
                            {"thought": True, "text": "private reasoning"},
                            {"text": OUTPUT},
                        ]
                    },
                }
            ],
            "modelVersion": "gemini-2.5-flash-001",
            "usageMetadata": {
                "promptTokenCount": 100,
                "cachedContentTokenCount": 10,
                "candidatesTokenCount": 15,
                "thoughtsTokenCount": 45,
            },
        }
    )
    result = _infer(HttpApiJudgeBackend("gemini", api_key=KEY, transport=transport))
    assert result.ok and result.raw_text == OUTPUT
    assert result.actual_model == "gemini-2.5-flash-001"
    assert result.usage == JudgeUsage(
        input_tokens=100, output_tokens=60, cache_read_tokens=10, reasoning_tokens=45
    )
    assert transport.request.full_url == (
        "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent"
    )
    assert transport.headers["x-goog-api-key"] == KEY
    assert transport.payload["contents"] == [
        {"role": "user", "parts": [{"text": "Example action"}]}
    ]
    assert transport.payload["generationConfig"] == {
        "maxOutputTokens": 128,
        "responseMimeType": "application/json",
    }
    compatible = Capture({"choices": [{"message": {"content": OUTPUT}}]})
    base = "https://generativelanguage.googleapis.com/v1beta/openai/"
    assert _infer(
        HttpApiJudgeBackend("gemini", base_url=base, api_key=KEY, transport=compatible)
    ).ok
    assert compatible.request.full_url == base + "chat/completions"
    assert compatible.headers["authorization"] == f"Bearer {KEY}"
    explicit_protocol = HttpApiJudgeBackend("gemini", protocol="openai_chat", api_key=KEY)
    assert explicit_protocol._request(REQUEST).full_url == base + "chat/completions"


@pytest.mark.parametrize(
    "base,body,endpoint",
    [
        (
            None,
            {
                "choices": [{"message": {"content": OUTPUT}}],
                "usage": {"prompt_tokens": 12, "completion_tokens": 8},
            },
            "/v1/chat/completions",
        ),
        (
            "http://localhost:11434/api/chat",
            {
                "message": {"content": OUTPUT},
                "done": True,
                "prompt_eval_count": 12,
                "eval_count": 8,
            },
            "/api/chat",
        ),
    ],
)
def test_ollama(base, body, endpoint):
    transport = Capture(body)
    result = _infer(
        HttpApiJudgeBackend(
            "ollama", model="local-model", base_url=base, api_key=KEY, transport=transport
        )
    )
    assert result.ok and result.usage == JudgeUsage(input_tokens=12, output_tokens=8)
    assert transport.request.full_url == (base or "http://127.0.0.1:11434" + endpoint)
    assert "authorization" not in transport.headers
    assert "x-api-key" not in transport.headers
    assert transport.payload["stream"] is False
    if endpoint == "/api/chat":
        assert transport.payload["format"] == "json"
        assert transport.payload["options"]["num_predict"] == 128
    else:
        assert transport.payload["max_tokens"] == 128


@pytest.mark.parametrize(
    "code,headers,status,after",
    [
        (401, {}, "auth_required", None),
        (403, {}, "auth_required", None),
        (429, {"Retry-After": "13.5"}, "rate_limited", 13.5),
        (429, {"Retry-After": KEY}, "rate_limited", None),
        (503, {}, "unavailable", None),
    ],
)
def test_http_failures(code, headers, status, after):
    def transport(request, timeout):
        raise HTTPError(request.full_url, code, KEY, headers, BytesIO(KEY.encode()))

    result = _infer(HttpApiJudgeBackend("anthropic", api_key=KEY, transport=transport))
    assert result.status == status
    assert result.retry_after_s == after
    assert KEY not in repr(result)


def test_retry_after_date():
    def transport(request, timeout):
        headers = Message()
        headers["Retry-After"] = formatdate(time.time() + 30, usegmt=True)
        raise HTTPError(request.full_url, 429, KEY, headers, None)

    result = _infer(HttpApiJudgeBackend("anthropic", api_key=KEY, transport=transport))
    assert result.status == "rate_limited"
    assert 28 < result.retry_after_s <= 30


@pytest.mark.parametrize(
    "error,status",
    [
        (socket.timeout(KEY), "timeout"),
        (URLError(TimeoutError(KEY)), "timeout"),
        (URLError(socket.gaierror(KEY)), "unavailable"),
        (ConnectionRefusedError(KEY), "unavailable"),
    ],
)
def test_transport_failures(error, status):
    def transport(request, timeout):
        raise error

    result = _infer(HttpApiJudgeBackend("deepseek", api_key=KEY, transport=transport))
    assert result.status == status
    assert KEY not in repr(result)


@pytest.mark.parametrize("body", [b"{broken", b"[]", b'{"usage": NaN}', b"\xff"])
def test_invalid_http_response(body):
    result = _infer(HttpApiJudgeBackend("anthropic", api_key=KEY, transport=lambda *_: body))
    assert result.status == "invalid_schema"


@pytest.mark.parametrize("text,reason", [("not JSON " + KEY, "end_turn"), (OUTPUT, "max_tokens")])
def test_invalid_output_retains_provider_usage(text, reason):
    transport = Capture(
        {
            "model": KEY,
            "content": [{"text": text}],
            "stop_reason": reason,
            "usage": {"input_tokens": 4, "output_tokens": 2},
        }
    )
    result = _infer(HttpApiJudgeBackend("anthropic", api_key=KEY, transport=transport))
    assert result.status == "invalid_schema" and result.raw_text is None
    assert result.usage.total_tokens() == 6
    assert KEY not in repr(result)


def test_deadline_cancellation_and_late_usage(monkeypatch):
    cancel = CancellationToken()
    now = [100.0]
    monkeypatch.setattr(judge_api.time, "monotonic", lambda: now[0])

    def late_transport(request, timeout):
        assert timeout == pytest.approx(0.25)
        now[0] += 0.5
        return b'{"content":[{"text":"{}"}],"usage":{"input_tokens":5,"output_tokens":1}}'

    backend = HttpApiJudgeBackend("anthropic", api_key=KEY, transport=late_transport)
    assert backend.infer(REQUEST, deadline=99.0).status == "expired"
    cancel.cancel()
    assert backend.infer(REQUEST, deadline=101.0, cancel=cancel).status == "cancelled"
    late = backend.infer(replace(REQUEST, attempt_id=""), deadline=100.25)
    assert late.status == "timeout" and late.parsed is None and late.attempt_id
    assert late.usage.total_tokens() == 6
    meter = JudgeMeter()
    assert meter.record_attempt(late, host="claude", root_session_id="root", stale=True)
    summary = meter.snapshot_for_root("root")
    assert summary.cost_known and summary.cost_usd > 0
    assert summary.stale_calls == summary.calls_failed == 1


@pytest.mark.parametrize("provider", ["anthropic", "openai_responses", "gemini"])
@pytest.mark.parametrize(
    "redirect,expected",
    [
        ("https://redirect.example/result", False),
        ("http://judge.example/result", False),
        ("https://judge.example:9443/result", False),
        ("https://judge.example/result", True),
    ],
)
def test_redirects_never_forward_credentials_cross_origin(
    monkeypatch, provider, redirect, expected
):
    def response(request, status, headers, data=b""):
        result = addinfourl(BytesIO(data), headers, request.full_url, status)
        result.msg = "response"
        return result

    class MockHTTPS(HTTPSHandler):
        def https_open(self, request):
            seen.append(request)
            headers = Message()
            if len(seen) == 1:
                headers["Location"] = redirect
                return response(request, 307, headers)
            body = {
                "content": [{"text": OUTPUT}],
                "output_text": OUTPUT,
                "candidates": [{"content": {"parts": [{"text": OUTPUT}]}}],
            }
            return response(request, 200, headers, json.dumps(body).encode())

    seen = []
    monkeypatch.setattr(judge_api, "HTTPSHandler", MockHTTPS)
    monkeypatch.setattr(judge_api.ssl, "create_default_context", lambda **_: None)
    monkeypatch.setattr(judge_api, "ProxyHandler", lambda *args: ProxyHandler({}))
    result = _infer(HttpApiJudgeBackend(provider, base_url="https://judge.example", api_key=KEY))
    assert result.ok is expected
    assert len(seen) == (2 if expected else 1)
    auth_header = {
        "anthropic": "x-api-key",
        "openai_responses": "authorization",
        "gemini": "x-goog-api-key",
    }[provider]
    sent = {name.lower(): value for name, value in seen[0].header_items()}
    assert KEY in sent[auth_header]
    if expected:
        assert seen[1].full_url == redirect
        assert seen[1].get_method() == "POST"
        assert seen[1].data == seen[0].data
        forwarded = {name.lower(): value for name, value in seen[1].header_items()}
        assert forwarded[auth_header] == sent[auth_header]
    else:
        assert result.failure_reason == "judge_api_http_307"
        assert KEY not in repr(result)


@pytest.mark.parametrize("has_certifi", [True, False])
def test_tls_uses_certifi_when_present(monkeypatch, has_certifi):
    bundle = "test/certifi/cacert.pem"
    module = SimpleNamespace(where=lambda: bundle) if has_certifi else None
    monkeypatch.setitem(sys.modules, "certifi", module)
    context_calls = []

    def make_context(**kwargs):
        context_calls.append(kwargs)

    class MockHTTPS(HTTPSHandler):
        def https_open(self, request):
            response = addinfourl(
                BytesIO(b'{"output_text":"{}"}'), Message(), request.full_url, 200
            )
            response.msg = "OK"
            return response

    monkeypatch.setattr(judge_api.ssl, "create_default_context", make_context)
    monkeypatch.setattr(judge_api, "HTTPSHandler", MockHTTPS)
    monkeypatch.setattr(judge_api, "ProxyHandler", lambda *args: ProxyHandler({}))
    assert _infer(HttpApiJudgeBackend("openai_responses", api_key=KEY)).ok
    assert context_calls == ([{"cafile": bundle}] if has_certifi else [{}])


def test_host_credentials_are_isolated(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-fake-ambient-key")
    only_deepseek = {"DEEPSEEK_API_KEY": KEY}
    for host in ("claude", "codex", "antigravity", "cursor", "unknown"):
        assert create_host_env_api_backend(host, environ=only_deepseek) is None
    dsh = create_host_env_api_backend("dsh", environ=only_deepseek)
    assert dsh.resolve_model(HostContext("dsh")).resolved_model == "deepseek-chat"
    assert not dsh.probe(HostContext("claude")).available
    assert _infer(dsh).status == "unavailable"
    claude = create_host_env_api_backend(
        "claude",
        environ={
            "ANTHROPIC_API_KEY": KEY,
            "ANTHROPIC_DEFAULT_HAIKU_MODEL": "test-haiku-model",
            "ANTHROPIC_BASE_URL": "https://anthropic.example/v1",
        },
    )
    assert claude.resolve_model(HostContext("claude")).resolved_model == "test-haiku-model"
    assert claude._request(REQUEST).full_url == "https://anthropic.example/v1/messages"
    google = create_host_env_api_backend("antigravity", environ={"GOOGLE_API_KEY": KEY})
    assert google.resolve_model(HostContext("antigravity")).resolved_model == "gemini-2.5-flash"
    assert KEY in google._request(REQUEST).headers.values()
    codex = create_host_env_api_backend("codex", environ={"OPENAI_API_KEY": KEY})
    assert codex._request(REQUEST).full_url == "https://api.openai.com/v1/responses"
    assert codex.resolve_model(HostContext("codex")).resolved_model == "gpt-4.1-mini"


@pytest.mark.parametrize("wire,path", [("responses", "responses"), ("chat", "chat/completions")])
def test_codex_reads_only_explicit_provider_env_key(tmp_path, monkeypatch, wire, path):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    codex_home = tmp_path / ".codex"
    codex_home.mkdir()
    config = codex_home / "config.toml"
    settings = (
        'model_provider = "example"\nmodel = "custom-cheap"\n[model_providers.example]\n'
        f'base_url = "https://custom.example/v1"\nenv_key = "EXAMPLE_API_KEY"\nwire_api = "{wire}"\n'
    )
    config.write_text(settings, encoding="utf-8")
    assert create_host_env_api_backend("codex", environ={"OPENAI_API_KEY": KEY}) is None
    env = {"OPENAI_API_KEY": "test-fake-unused-key", "EXAMPLE_API_KEY": KEY}
    backend = create_host_env_api_backend("codex", environ=env, model_override="custom-override")
    request = backend._request(REQUEST)
    assert request.full_url == f"https://custom.example/v1/{path}"
    assert request.get_header("Authorization") == f"Bearer {KEY}"
    assert backend.resolve_model(HostContext("codex")).resolved_model == "custom-override"
    config.write_text(
        settings + 'experimental_bearer_token = "test-fake-inline-token"', encoding="utf-8"
    )
    assert create_host_env_api_backend("codex", environ=env) is None
    config.write_text(settings.replace("EXAMPLE_API_KEY", "DEEPSEEK_API_KEY"), encoding="utf-8")
    assert create_host_env_api_backend("codex", environ={"DEEPSEEK_API_KEY": KEY}) is None


def test_custom_backend_uses_only_the_configured_env_key():
    settings = SemanticConfig(
        api_fallback={
            "provider": "openai",
            "protocol": "responses",
            "base_url": "https://custom.example/v1",
            "api_key_env": "JUDGE_KEY",
            "model": "custom-cheap",
        }
    )
    spec = settings.api_fallback
    assert create_custom_api_backend(spec, environ={"OPENAI_API_KEY": KEY}) is None
    backend = create_custom_api_backend(spec, environ={"JUDGE_KEY": KEY})
    assert backend.probe(HostContext("cursor")).available
    assert backend._request(REQUEST).get_header("Authorization") == f"Bearer {KEY}"
    assert (
        create_custom_api_backend(
            {**spec, "base_url": f"https://custom.example?key={KEY}"}, environ={"JUDGE_KEY": KEY}
        )
        is None
    )
    assert (
        create_custom_api_backend({"provider": "ollama", "model": "local"}, environ={}) is not None
    )
    assert (
        create_custom_api_backend(
            {"provider": "ollama", "model": "local", "base_url": "https://remote.example"},
            environ={},
        )
        is None
    )


def _attempt(attempt_id, model, *, usage=None, backend="custom_api:openai_chat", ok=True):
    return JudgeResult(
        status="ok" if ok else "invalid_schema",
        parsed={} if ok else None,
        attempt_id=attempt_id,
        actual_model=model,
        backend_id=backend,
        backend_kind="custom_api",
        usage=usage,
    )


def test_meter_records_stale_cost_once_and_exports_aux_usage():
    meter = JudgeMeter()
    usage = JudgeUsage(
        input_tokens=100,
        output_tokens=20,
        cache_read_tokens=30,
        cache_write_tokens=10,
        reasoning_tokens=5,
    )
    attempt = _attempt(
        "attempt-1", "claude-haiku-4-5-20251001", usage=usage, ok=False, backend="host_api:claude"
    )
    assert meter.record_attempt(
        attempt,
        host="claude",
        root_session_id="root",
        scope_id="child",
        purpose="finish",
        stale=True,
    )
    assert not meter.record_attempt(attempt, host="codex", root_session_id="other")
    summary = meter.snapshot_for_root("root")
    assert summary.calls_ok == 0
    assert summary.calls_total == summary.calls_failed == summary.stale_calls == 1
    assert summary.total_tokens == 120 and summary.reasoning_tokens == 5
    assert summary.cost_known and summary.cost_usd == pytest.approx(0.0001755)
    assert summary.per_backend["host_api:claude"].cache_write_tokens == 10
    assert summary.per_model[attempt.actual_model].cost_usd == summary.cost_usd
    assert meter.snapshot_for_root("other").calls_total == 0
    with pytest.raises(FrozenInstanceError):
        summary.total_tokens = 0
    with pytest.raises(TypeError):
        summary.per_model["fake"] = summary
    aux = meter.to_aux_usage_dict("root")
    assert json.loads(json.dumps(aux)) == aux
    assert aux["usage_role"] == "semantic_judge"
    assert aux["calls"] == 1 and aux["model"] == attempt.actual_model
    assert aux["input_tokens"] == 100 and aux["output_tokens"] == 20
    assert aux["cost_usd"] == summary.cost_usd
    net = compute_net_savings(gross_saved_tokens=600, gross_saved_usd=0.001, judge_summary=summary)
    assert net.net_saved_tokens == 480
    assert net.net_saved_usd == pytest.approx(0.0008245)
    assert net.judge_overhead_ratio == pytest.approx(0.2)


@pytest.mark.parametrize(
    "model,rates",
    [
        ("claude-haiku-5-5", (0.10, 0.50, 0.01)),
        ("claude-3-5-haiku-20241022", (0.80, 4.00, 0.08)),
        ("gpt-4o-mini-2024-07-18", (0.15, 0.60, 0.075)),
        ("gpt-5-mini", (0.25, 2.00, 0.025)),
        ("gpt-5.4-mini-2026-03-17", (0.75, 4.50, 0.075)),
        ("gpt-6-luna", (0.20, 1.20, 0.02)),
        ("deepseek-chat", (0.14, 0.28, 0.014)),
        ("deepseek-flash", (0.14, 0.28, 0.014)),
        ("gemini-2.5-flash", (0.30, 2.50, 0.03)),
        ("gemini-2.0-flash-001", (0.10, 0.40, 0.025)),
    ],
)
def test_cheap_model_prices(model, rates):
    meter = JudgeMeter()
    result = _attempt(
        "attempt",
        model,
        usage=JudgeUsage(
            input_tokens=100, output_tokens=20, cache_read_tokens=40, reasoning_tokens=10
        ),
    )
    meter.record_attempt(result, host="codex", root_session_id="root")
    assert meter.snapshot_for_root("root").cost_usd == pytest.approx(
        (60 * rates[0] + 20 * rates[1] + 40 * rates[2]) / 1_000_000,
        abs=1e-12,
    )


@pytest.mark.parametrize("usage", [None, JudgeUsage(input_tokens=10, output_tokens=5)])
def test_unknown_cloud_price_propagates(usage, tmp_path):
    meter = JudgeMeter()
    known = _attempt("one", "cloud-with-explicit-charge", usage=JudgeUsage(cost_usd=0.002))
    free = _attempt("two", "local-model", backend="custom_api:ollama", usage=usage)
    unknown = _attempt("three", "unknown-cloud-model", usage=usage)
    for attempt in (known, free, unknown):
        assert meter.record_attempt(attempt, host="codex", root_session_id="root")
    summary = meter.snapshot_for_root("root")
    assert summary.calls_total == summary.calls_ok == 3
    assert summary.per_model[known.actual_model].cost_usd == 0.002
    assert summary.per_model[free.actual_model].cost_usd == 0.0
    assert summary.per_model[unknown.actual_model].cost_usd is None
    assert not summary.cost_known and summary.cost_usd is None
    aux_usage = meter.to_aux_usage_dict("root")
    assert aux_usage["cost_usd"] is None
    ledger = SessionLedgerStore(tmp_path)
    ledger.upsert_session("root", aux_usage=aux_usage)
    assert ledger.get_session("root")["aux_usage"] == aux_usage
    report = compute_net_savings(gross_saved_tokens=0, gross_saved_usd=0.001, judge_summary=summary)
    assert report.net_saved_tokens == -summary.total_tokens
    assert report.net_saved_usd is report.judge_overhead_ratio is None
    empty = meter.snapshot_for_root("empty")
    assert empty.cost_known and empty.cost_usd == 0.0
    assert (
        compute_net_savings(
            gross_saved_tokens=1, gross_saved_usd=None, judge_summary=empty
        ).net_saved_usd
        is None
    )


def test_host_base_urls_model_tier_and_input_budget(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    codex = create_host_env_api_backend(
        "codex",
        environ={"OPENAI_API_KEY": KEY, "OPENAI_BASE_URL": "https://openai-proxy.example/v1"},
    )
    assert codex._request(REQUEST).full_url == "https://openai-proxy.example/v1/responses"
    assert codex.resolve_model(HostContext("codex"), "cheap").resolved_model == "gpt-4.1-mini"
    assert codex.resolve_model(HostContext("codex"), "default").resolved_model == "gpt-4.1"
    default_req = replace(REQUEST, host="codex", model_tier="default")
    assert json.loads(codex._request(default_req).data)["model"] == "gpt-4.1"

    dsh = create_host_env_api_backend(
        "dsh",
        environ={"DEEPSEEK_API_KEY": KEY, "DEEPSEEK_BASE_URL": "https://ds-proxy.example/v1"},
    )
    assert dsh._request(REQUEST).full_url == "https://ds-proxy.example/v1/chat/completions"

    gemini = create_host_env_api_backend(
        "antigravity",
        environ={
            "GEMINI_API_KEY": KEY,
            "GOOGLE_GEMINI_BASE_URL": "https://gemini-proxy.example/v1beta",
        },
    )
    assert gemini._request(REQUEST).full_url.startswith(
        "https://gemini-proxy.example/v1beta/models/gemini-2.5-flash:generateContent"
    )
    assert gemini.resolve_model(HostContext("antigravity"), "default").resolved_model == "gemini-2.5-pro"

    # Prompt truncation enforces max_input_tokens safely.
    transport = Capture({"output_text": OUTPUT})
    backend = HttpApiJudgeBackend("openai_responses", api_key=KEY, transport=transport)
    huge = replace(
        REQUEST,
        messages=({"role": "user", "content": "文" * 5000},),
        budget=JudgeBudget(max_input_tokens=40, max_output_tokens=64, timeout_ms=1000),
    )
    assert _infer(backend, huge).ok
    total_bytes = sum(len(m["content"].encode("utf-8")) for m in transport.payload["input"])
    assert total_bytes <= 40 * 4


def test_meter_concurrent_calls_and_snapshots():
    meter = JudgeMeter()

    def record(index):
        result = _attempt(
            f"attempt-{index % 20}",
            "deepseek-flash",
            usage=JudgeUsage(input_tokens=3, output_tokens=2),
        )
        added = meter.record_attempt(result, host="dsh", root_session_id="root")
        summary = meter.snapshot_for_root("root")
        assert summary.total_tokens == summary.calls_total * 5
        return added

    with ThreadPoolExecutor(max_workers=12) as pool:
        assert sum(pool.map(record, range(240))) == 20
    final = meter.snapshot_for_root("root")
    assert final.calls_ok == 20 and final.total_tokens == 100
