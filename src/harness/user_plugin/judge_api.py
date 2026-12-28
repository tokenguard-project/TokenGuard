"""Stateless HTTP backends for semantic judge requests."""

from __future__ import annotations

import json
import math
import os
import ssl
import time
import tomllib
from collections.abc import Callable, Mapping
from email.message import Message
from email.utils import parsedate_to_datetime
from http.client import HTTPException
from ipaddress import ip_address
from pathlib import Path
from typing import Any, cast
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlsplit
from urllib.request import (
    HTTPRedirectHandler,
    HTTPSHandler,
    ProxyHandler,
    Request,
    build_opener,
)
from uuid import uuid4

from .config import ConfigError, SemanticConfig
from .host_metadata import HOST_METADATA_TABLE
from .judge_contracts import (
    BackendCapabilities,
    BackendKind,
    CancellationToken,
    HostContext,
    JudgeRequest,
    JudgeResult,
    JudgeStatus,
    JudgeUsage,
    ModelResolution,
    ModelTier,
    SemanticJudgeBackend,
    extract_json_object,
)

__all__ = ["HttpApiJudgeBackend", "create_host_env_api_backend", "create_custom_api_backend"]

_HAIKU_MODEL = "claude-haiku-4-5-20251001"
_SONNET_MODEL = "claude-sonnet-4-5-20250929"
_BASE_URLS = {
    "anthropic": "https://api.anthropic.com",
    "openai_responses": "https://api.openai.com",
    "openai_chat": "https://api.openai.com",
    "deepseek": "https://api.deepseek.com",
    "gemini": "https://generativelanguage.googleapis.com",
    "ollama": "http://127.0.0.1:11434",
}
_DEFAULT_MODELS = {
    "anthropic": "haiku",
    "openai_responses": "gpt-4.1-mini",
    "openai_chat": "gpt-4.1-mini",
    "deepseek": "deepseek-chat",
    "gemini": "gemini-2.5-flash",
}
_DEFAULT_TIER_MODELS = {
    "anthropic": _SONNET_MODEL,
    "openai_responses": "gpt-4.1",
    "openai_chat": "gpt-4.1",
    "deepseek": "deepseek-chat",
    "gemini": "gemini-2.5-pro",
}
_HOST_PROVIDERS = {
    "claude": "anthropic",
    "codex": "openai_responses",
    "dsh": "deepseek",
    "antigravity": "gemini",
}
_MAX_RESPONSE_BYTES = 1024 * 1024
_JSON_INSTRUCTION = "Return exactly one JSON object."
_Transport = Callable[[Request, float], bytes]


def _string(value: Any) -> str | None:
    return (value.strip() or None) if isinstance(value, str) else None


def _origin(url: str) -> tuple[str, str, int]:
    if any(character.isspace() or ord(character) < 32 for character in url):
        raise ValueError("Invalid judge API URL")
    parts = urlsplit(url)
    if (
        parts.scheme not in {"http", "https"}
        or not parts.hostname
        or parts.username is not None
        or "\\" in parts.netloc
    ):
        raise ValueError("Invalid judge API URL")
    port = parts.port
    if port is None:
        port = 443 if parts.scheme == "https" else 80
    return parts.scheme, parts.hostname, port


def _is_loopback(hostname: str) -> bool:
    if hostname == "localhost":
        return True
    try:
        return ip_address(hostname).is_loopback
    except ValueError:
        return False


class _SameOriginRedirectHandler(HTTPRedirectHandler):
    http_error_308 = HTTPRedirectHandler.http_error_302

    def redirect_request(
        self,
        req: Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Message,
        newurl: str,
    ) -> Request:
        try:
            same_origin = _origin(req.full_url) == _origin(newurl)
        except ValueError:
            same_origin = False
        if not same_origin or code not in {307, 308}:
            # A judge POST carries the prompt as well as its credentials.
            raise HTTPError(req.full_url, code, "Judge API redirect refused", headers, fp)
        return Request(
            newurl,
            data=req.data,
            headers=dict(req.header_items()),
            origin_req_host=req.origin_req_host,
            unverifiable=True,
            method=req.get_method(),
        )


def _http_transport(request: Request, timeout: float, *, local: bool) -> bytes:
    try:
        import certifi
    except ImportError:
        context = ssl.create_default_context()
    else:
        context = ssl.create_default_context(cafile=certifi.where())
    proxy = ProxyHandler({}) if local else ProxyHandler()
    opener = build_opener(proxy, HTTPSHandler(context=context), _SameOriginRedirectHandler())
    with opener.open(request, timeout=timeout) as response:
        return cast(bytes, response.read(_MAX_RESPONSE_BYTES + 1))


def _retry_after(value: str | None) -> float | None:
    if not value:
        return None
    try:
        seconds = float(value)
    except ValueError:
        try:
            date = parsedate_to_datetime(value)
            if date.tzinfo is None:
                return None
            seconds = max(0.0, date.timestamp() - time.time())
        except (ValueError, OverflowError):
            return None
    return seconds if math.isfinite(seconds) and seconds >= 0 else None


def _endpoint(base: str, suffix: str, version: str = "/v1") -> str:
    path = urlsplit(base).path.rstrip("/")
    if path.endswith(suffix):
        return base
    return base + (suffix if path else version + suffix)


def _object(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _array(value: Any) -> list[Any]:
    return value if isinstance(value, list) else []


def _first(value: Any) -> Mapping[str, Any]:
    items = _array(value)
    return _object(items[0]) if items else {}


def _count(value: Any) -> int:
    return value if type(value) is int and value >= 0 else 0


def _reject_json_constant(value: str) -> None:
    raise ValueError("Invalid JSON constant")


def _usage(
    source: Mapping[str, Any],
    input_field: str,
    output_field: str,
    *,
    cache_read: int = 0,
    cache_write: int = 0,
    reasoning: int = 0,
    separate_cache: bool = False,
    separate_reasoning: bool = False,
) -> JudgeUsage | None:
    counts = source.get(input_field), source.get(output_field)
    observed = tuple(type(value) is int and value >= 0 for value in counts)
    if not any(observed) and not (cache_read or cache_write or reasoning):
        return None
    input_tokens, output_tokens = map(_count, counts)
    return JudgeUsage(
        input_tokens=input_tokens + (cache_read + cache_write if separate_cache else 0),
        output_tokens=output_tokens + (reasoning if separate_reasoning else 0),
        cache_read_tokens=cache_read,
        cache_write_tokens=cache_write,
        reasoning_tokens=reasoning,
        measurement_kind="measured" if all(observed) else "unavailable",
    )


def _read_response(wire: str, body: Mapping[str, Any]) -> tuple[str, JudgeUsage | None]:
    usage = _object(body.get("usage"))
    if wire == "anthropic":
        text = _string(_first(body.get("content")).get("text"))
        return (text or "") if body.get("stop_reason") != "max_tokens" else "", _usage(
            usage,
            "input_tokens",
            "output_tokens",
            separate_cache=True,
            cache_read=_count(usage.get("cache_read_input_tokens")),
            cache_write=_count(usage.get("cache_creation_input_tokens")),
        )
    if wire == "openai_responses":
        text = _string(body.get("output_text")) or "".join(
            part["text"]
            for item in _array(body.get("output"))
            for value in _array(_object(item).get("content"))
            if (part := _object(value)).get("type") in ("output_text", None)
            and isinstance(part.get("text"), str)
        )
        return text if body.get("status") in (None, "completed") else "", _usage(
            usage,
            "input_tokens",
            "output_tokens",
            cache_read=_count(_object(usage.get("input_tokens_details")).get("cached_tokens")),
            reasoning=_count(_object(usage.get("output_tokens_details")).get("reasoning_tokens")),
        )
    if wire == "gemini":
        candidate = _first(body.get("candidates"))
        text = "".join(
            part["text"]
            for value in _array(_object(candidate.get("content")).get("parts"))
            if isinstance((part := _object(value)).get("text"), str) and not part.get("thought")
        )
        usage = _object(body.get("usageMetadata"))
        return text if candidate.get("finishReason") in (None, "STOP") else "", _usage(
            usage,
            "promptTokenCount",
            "candidatesTokenCount",
            separate_reasoning=True,
            cache_read=_count(usage.get("cachedContentTokenCount")),
            reasoning=_count(usage.get("thoughtsTokenCount")),
        )
    if wire == "ollama":
        text = _string(_object(body.get("message")).get("content")) or ""
        return text if body.get("done_reason") != "length" else "", _usage(
            body, "prompt_eval_count", "eval_count"
        )
    choice = _first(body.get("choices"))
    text = _string(_object(choice.get("message")).get("content")) or ""
    cached = _object(usage.get("prompt_tokens_details")).get("cached_tokens")
    if cached is None:
        cached = usage.get("prompt_cache_hit_tokens")
    return text if choice.get("finish_reason") in (None, "stop") else "", _usage(
        usage,
        "prompt_tokens",
        "completion_tokens",
        cache_read=_count(cached),
        reasoning=_count(_object(usage.get("completion_tokens_details")).get("reasoning_tokens")),
    )


class HttpApiJudgeBackend(SemanticJudgeBackend):
    """Issue one provider request per attempt using a urllib-style transport.

    The transport accepts a prepared Request and a timeout in seconds, returns
    response bytes, and raises HTTPError for HTTP failures.
    """

    def __init__(
        self,
        provider: str,
        *,
        model: str | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
        host: str | None = None,
        protocol: str | None = None,
        transport: _Transport | None = None,
        supports_json_mode: bool | None = None,
        environ: Mapping[str, str] | None = None,
    ) -> None:
        self.provider = provider
        self.host = host
        self.backend_kind: BackendKind = "host_api" if host else "custom_api"
        self.backend_id = f"{self.backend_kind}:{host or provider}"
        self._base = (base_url or _BASE_URLS.get(provider, "")).rstrip("/")
        _, hostname, _ = _origin(self._base)
        if "?" in self._base or "#" in self._base:
            raise ValueError("Judge API URL must omit queries and fragments")
        self._local = provider == "ollama"
        if self._local and not _is_loopback(hostname):
            raise ValueError("Ollama judge requires a loopback endpoint")
        self._wire = _wire_protocol(provider, protocol, urlsplit(self._base).path)
        if provider == "gemini" and self._wire == "chat" and self._base == _BASE_URLS["gemini"]:
            self._base += "/v1beta/openai"
        self._json_mode = (
            provider != "openai_compatible" if supports_json_mode is None else supports_json_mode
        )
        self._transport = transport
        self._api_key = None if self._local else _string(api_key)
        if self._api_key and (not self._api_key.isascii() or not self._api_key.isprintable()):
            raise ValueError("Invalid judge API credential")
        env = os.environ if environ is None else environ
        default_model = _DEFAULT_MODELS.get(provider) or _DEFAULT_MODELS.get(self._wire)
        if default_model is None and host == "codex":
            default_model = _DEFAULT_MODELS["openai_responses"]
        explicit_model = _string(model)
        alias = explicit_model or default_model
        resolved = default_model if alias == "auto-cheap" else alias
        if self._wire == "anthropic" and resolved == "haiku":
            resolved = _string(env.get("ANTHROPIC_DEFAULT_HAIKU_MODEL")) or _HAIKU_MODEL
            if resolved == "haiku":
                resolved = _HAIKU_MODEL
        if not resolved or resolved == "auto-cheap":
            raise ValueError("Judge API requires a concrete model")
        self._alias = alias or resolved
        self._model = resolved
        self._explicit_model = (
            explicit_model is not None and explicit_model != "auto-cheap"
        )
        default_tier = _DEFAULT_TIER_MODELS.get(provider) or _DEFAULT_TIER_MODELS.get(self._wire)
        if default_tier is None and host == "codex":
            default_tier = _DEFAULT_TIER_MODELS["openai_responses"]
        if self._wire == "anthropic":
            default_tier = _string(env.get("ANTHROPIC_MODEL")) or default_tier
        self._default_tier_model = default_tier or resolved

    def _model_for_tier(self, tier: ModelTier, host_model_id: str | None = None) -> str:
        if self._explicit_model or tier == "cheap":
            return self._model
        return _string(host_model_id) or self._default_tier_model

    def probe(self, context: HostContext) -> BackendCapabilities:
        available = (self.host is None or self.host == context.host) and bool(
            self._local or self._api_key
        )
        return BackendCapabilities(
            backend_id=self.backend_id,
            backend_kind=self.backend_kind,
            host=self.host,
            available=available,
            reason=None if available else "host_or_credentials_unavailable",
        )

    def resolve_model(
        self, context: HostContext, tier: ModelTier = "cheap"
    ) -> ModelResolution | None:
        if not self.probe(context).available:
            return None
        resolved = self._model_for_tier(tier, context.host_model_id)
        alias = self._alias if tier == "cheap" or self._explicit_model else "default"
        return ModelResolution(alias, resolved, tier, self.provider)

    @staticmethod
    def _truncate_messages(
        instruction: str,
        messages: tuple[Mapping[str, str], ...],
        max_input_tokens: int,
    ) -> list[dict[str, str]]:
        """Enforce max_input_tokens using a conservative 4 UTF-8 bytes/token cap."""
        max_bytes = max_input_tokens * 4
        inst_bytes = instruction.encode("utf-8")
        if len(inst_bytes) >= max_bytes:
            kept_inst = inst_bytes[:max_bytes].decode("utf-8", errors="ignore")
            return [{"role": "system", "content": kept_inst}]
        remaining = max_bytes - len(inst_bytes)
        result: list[dict[str, str]] = [{"role": "system", "content": instruction}]
        for message in messages:
            role = str(message.get("role", "user"))
            content = str(message.get("content", ""))
            raw = content.encode("utf-8")
            if len(raw) <= remaining:
                result.append({"role": role, "content": content})
                remaining -= len(raw)
            else:
                if remaining > 0:
                    trimmed = raw[:remaining].decode("utf-8", errors="ignore")
                    result.append({"role": role, "content": trimmed})
                    remaining = 0
                break
        return result

    def _request(self, request: JudgeRequest) -> Request:
        instruction = _JSON_INSTRUCTION
        if request.json_schema is not None:
            instruction += " Match this schema: " + json.dumps(
                dict(request.json_schema), ensure_ascii=False
            )
        messages = self._truncate_messages(
            instruction, request.messages, request.budget.max_input_tokens
        )
        model_id = self._model_for_tier(request.model_tier)
        limit = request.budget.max_output_tokens
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        wire = self._wire
        payload: dict[str, Any]
        if wire == "anthropic":
            headers.update({"x-api-key": self._api_key or "", "anthropic-version": "2023-06-01"})
            system, conversation = _split_system(messages)
            endpoint = _endpoint(self._base, "/messages")
            payload = {
                "model": model_id,
                "system": system,
                "messages": conversation,
                "max_tokens": limit,
            }
        elif wire == "gemini":
            headers["x-goog-api-key"] = self._api_key or ""
            system, conversation = _split_system(messages)
            model = quote(model_id.removeprefix("models/"), safe="")
            endpoint = _endpoint(self._base, f"/models/{model}:generateContent", "/v1beta")
            payload = {
                "systemInstruction": {"parts": [{"text": system}]},
                "contents": [
                    {
                        "role": "model" if message["role"] == "assistant" else "user",
                        "parts": [{"text": message["content"]}],
                    }
                    for message in conversation
                ],
                "generationConfig": {
                    "maxOutputTokens": limit,
                    "responseMimeType": "application/json",
                },
            }
        elif wire == "ollama":
            endpoint = _endpoint(self._base.removesuffix("/api"), "/api/chat", "")
            payload = {
                "model": model_id,
                "messages": messages,
                "stream": False,
                "format": "json",
                "options": {"num_predict": limit},
            }
        elif wire == "openai_responses":
            headers["Authorization"] = f"Bearer {self._api_key}"
            endpoint = _endpoint(self._base, "/responses")
            payload = {
                "model": model_id,
                "input": messages,
                "store": False,
                "max_output_tokens": limit,
                "text": {"format": {"type": "json_object"}},
            }
        else:
            if not self._local:
                headers["Authorization"] = f"Bearer {self._api_key}"
            endpoint = _endpoint(self._base, "/chat/completions")
            max_field = "max_completion_tokens" if self.provider == "openai_chat" else "max_tokens"
            payload = {
                "model": model_id,
                "messages": messages,
                "stream": False,
                max_field: limit,
            }
            if self._json_mode:
                payload["response_format"] = {"type": "json_object"}
        return Request(
            endpoint,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers=headers,
            method="POST",
        )

    def infer(
        self,
        request: JudgeRequest,
        *,
        deadline: float,
        cancel: CancellationToken | None = None,
    ) -> JudgeResult:
        started = time.monotonic()
        attempt_id = request.attempt_id or uuid4().hex
        usage: JudgeUsage | None = None
        actual_model: str | None = None

        def result(
            status: JudgeStatus,
            reason: str | None = None,
            *,
            parsed: Mapping[str, Any] | None = None,
            raw_text: str | None = None,
            retry_after_s: float | None = None,
        ) -> JudgeResult:
            return JudgeResult(
                status=status,
                failure_reason=reason,
                backend_id=self.backend_id,
                backend_kind=self.backend_kind,
                requested_model=self._alias,
                actual_model=actual_model,
                usage=usage,
                attempt_id=attempt_id,
                latency_ms=int((time.monotonic() - started) * 1000),
                parsed=parsed,
                raw_text=raw_text,
                retry_after_s=retry_after_s,
            )

        if cancel is not None and cancel.is_cancelled:
            return result("cancelled", "judge_cancelled")
        if deadline <= started:
            return result("expired", "judge_deadline_elapsed")
        if self.host is not None and request.host != self.host:
            return result("unavailable", "judge_host_mismatch")
        if not (self._api_key or self._local):
            return result("auth_required", "judge_api_credential_missing")
        if (
            min(
                request.budget.max_input_tokens,
                request.budget.max_output_tokens,
                request.budget.timeout_ms,
            )
            <= 0
        ):
            return result("budget_exhausted", "judge_budget_exhausted")
        stop_at = min(deadline, started + request.budget.timeout_ms / 1000)
        try:
            http_request = self._request(request)
            remaining = stop_at - time.monotonic()
            if remaining <= 0:
                return result("timeout", "judge_api_timeout")
            if cancel is not None and cancel.is_cancelled:
                return result("cancelled", "judge_cancelled")
            if self._transport is None:
                data = _http_transport(http_request, remaining, local=self._local)
            else:
                data = self._transport(http_request, remaining)
        except HTTPError as exc:
            exc.close()
            if type(exc.code) is not int or not 100 <= exc.code <= 599:
                return result("error", "judge_api_http_error")
            if exc.code in {401, 403}:
                return result("auth_required", "judge_api_auth_required")
            if exc.code == 429:
                retry_after = exc.headers.get("Retry-After") if exc.headers else None
                return result(
                    "rate_limited",
                    "judge_api_rate_limited",
                    retry_after_s=_retry_after(retry_after),
                )
            if exc.code in {404, 502, 503, 504}:
                return result("unavailable", f"judge_api_http_{exc.code}")
            return result("error", f"judge_api_http_{exc.code}")
        except (URLError, TimeoutError) as exc:
            if isinstance(exc, TimeoutError) or isinstance(
                getattr(exc, "reason", None), TimeoutError
            ):
                return result("timeout", "judge_api_timeout")
            return result("unavailable", "judge_api_connection_failed")
        except (OSError, HTTPException):
            return result("unavailable", "judge_api_connection_failed")
        except (ValueError, TypeError, KeyError, RecursionError):
            return result("error", "judge_api_request_failed")

        try:
            if len(data) > _MAX_RESPONSE_BYTES:
                return result("invalid_schema", "judge_api_response_too_large")
            body = json.loads(data, parse_constant=_reject_json_constant)
        except (ValueError, TypeError, RecursionError):
            return result("invalid_schema", "judge_api_invalid_response_json")
        if not isinstance(body, dict):
            return result("invalid_schema", "judge_api_response_not_object")
        raw_text, usage = _read_response(self._wire, body)
        reported_model = _string(body.get("modelVersion" if self._wire == "gemini" else "model"))
        if reported_model and self._api_key and self._api_key in reported_model:
            reported_model = None
        actual_model = reported_model or self._model_for_tier(request.model_tier)
        if cancel is not None and cancel.is_cancelled:
            return result("cancelled", "judge_cancelled")
        if time.monotonic() >= stop_at:
            return result("timeout", "judge_api_timeout")
        parsed = extract_json_object(raw_text)
        if parsed is None:
            return result("invalid_schema", "judge_api_invalid_judge_output")
        return result("ok", parsed=parsed, raw_text=raw_text)

    def close(self) -> None:
        """HTTP requests own their connections and close them after each call."""


def _split_system(messages: list[dict[str, str]]) -> tuple[str, list[dict[str, str]]]:
    system = []
    conversation = []
    for message in messages:
        if message["role"] in {"system", "developer"}:
            system.append(message["content"])
        else:
            conversation.append(message)
    return "\n\n".join(system), conversation


def _wire_protocol(provider: str, protocol: str | None, path: str) -> str:
    path = path.rstrip("/")
    if provider == "anthropic" and protocol in {None, "anthropic", "messages"}:
        return "anthropic"
    if provider == "gemini" and protocol in {None, "gemini", "generate_content"}:
        return "chat" if path.endswith(("/openai", "/chat/completions")) else "gemini"
    if provider == "ollama" and protocol in {"native", "api_chat"}:
        return "ollama"
    if provider == "ollama" and protocol in {None, "ollama"}:
        if path.endswith(("/v1", "/chat/completions")):
            return "chat"
        return "ollama" if protocol == "ollama" or path.endswith(("/api", "/api/chat")) else "chat"
    if provider in {"openai", "openai_responses", "openai_compatible"} and protocol in {
        "responses",
        "openai_responses",
    }:
        return "openai_responses"
    if provider in {"openai", "openai_responses"} and protocol is None:
        return "openai_responses"
    if provider in {
        "openai",
        "openai_chat",
        "openai_compatible",
        "deepseek",
        "gemini",
        "ollama",
    } and protocol in {
        "chat",
        "chat_completions",
        "openai_chat",
        "openai_compatible",
    }:
        return "chat"
    if provider in {"openai_chat", "openai_compatible", "deepseek"} and protocol in {
        None,
        provider,
    }:
        return "chat"
    raise ValueError("Unsupported judge API protocol")


def _codex_config(env: Mapping[str, str]) -> Mapping[str, Any]:
    try:
        home = _string(env.get("CODEX_HOME"))
        config = (Path(home) if home else Path.home() / ".codex") / "config.toml"
        with config.open("rb") as stream:
            return tomllib.load(stream)
    except (OSError, ValueError, RuntimeError):
        return {}


def _codex_provider(config: Mapping[str, Any], env: Mapping[str, str]) -> dict[str, Any] | None:
    provider = _string(config.get("model_provider"))
    if provider in {None, "openai"}:
        return {}
    spec = _object(_object(config.get("model_providers")).get(provider))
    if spec.get("requires_openai_auth") or spec.keys() & {
        "auth",
        "experimental_bearer_token",
        "bearer_token",
        "oauth",
        "command",
    }:
        return None
    key_env, base_url, wire = (
        _string(spec.get(name)) for name in ("env_key", "base_url", "wire_api")
    )
    if not key_env or not base_url or wire not in {"responses", "chat", "chat_completions"}:
        return None
    if (
        any(
            key_env.upper() in meta.env_api_key_candidates
            for name, meta in HOST_METADATA_TABLE.items()
            if name != "codex"
        )
        or key_env.upper() == "CURSOR_API_KEY"
    ):
        return None
    return {
        "api_key": _string(env.get(key_env)),
        "base_url": base_url,
        "protocol": wire,
        "provider": "openai_compatible",
    }


def create_host_env_api_backend(
    host: str,
    *,
    environ: Mapping[str, str] | None = None,
    model_override: str | None = None,
) -> HttpApiJudgeBackend | None:
    """Resolve only the environment credentials belonging to this host."""
    provider = _HOST_PROVIDERS.get(host)
    if provider is None:
        return None
    env = os.environ if environ is None else environ
    metadata = HOST_METADATA_TABLE[host]
    key = next(
        (
            value
            for name in metadata.env_api_key_candidates
            if (value := _string(env.get(name))) is not None
        ),
        None,
    )
    options: dict[str, Any] = {"provider": provider, "api_key": key}
    model = _string(model_override)
    if host == "claude":
        options["base_url"] = _string(env.get("ANTHROPIC_BASE_URL"))
    elif host == "dsh":
        options["base_url"] = _string(env.get("DEEPSEEK_BASE_URL"))
    elif host == "antigravity":
        options["base_url"] = _string(
            env.get("GEMINI_BASE_URL") or env.get("GOOGLE_GEMINI_BASE_URL")
        )
    elif host == "codex":
        config = _codex_config(env)
        custom = _codex_provider(config, env)
        if custom is None:
            return None
        if custom:
            options.update(custom)
            if not model or model == "auto-cheap":
                model = _string(config.get("model")) or model
        else:
            options["base_url"] = _string(env.get("OPENAI_BASE_URL"))
    if not options["api_key"]:
        return None
    try:
        return HttpApiJudgeBackend(host=host, model=model, environ=env, **options)
    except ValueError:
        return None


def create_custom_api_backend(
    spec: Mapping[str, Any],
    *,
    environ: Mapping[str, str] | None = None,
) -> HttpApiJudgeBackend | None:
    """Build an explicit API fallback using only its named environment key."""
    try:
        spec = SemanticConfig(api_fallback=dict(spec)).api_fallback or {}
    except ConfigError:
        return None
    provider = _string(spec.get("provider"))
    if not provider:
        return None
    protocol = _string(spec.get("protocol"))
    env = os.environ if environ is None else environ
    key_env = _string(spec.get("api_key_env"))
    key = _string(env.get(key_env)) if provider != "ollama" and key_env else None
    if provider != "ollama" and key is None:
        return None
    base = _string(spec.get("base_url"))
    if provider == "openai":
        provider = (
            "openai_chat"
            if protocol in {"chat", "chat_completions", "openai_chat"}
            else "openai_responses"
        )
    try:
        return HttpApiJudgeBackend(
            provider,
            base_url=base,
            model=_string(spec.get("model")),
            api_key=key,
            protocol=protocol,
            environ=env,
        )
    except ValueError:
        return None
