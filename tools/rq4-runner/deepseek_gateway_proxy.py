"""Shared localhost read-only DeepSeek gateway proxy for all four harnesses.

Serves three wire protocols on ``127.0.0.1`` while enforcing:

1. Hard DeepSeek-only security and billing invariants: only allowed upstream
   hosts (``api.deepseek.com`` plus loopback for unit tests) may be configured,
   and any request naming a non-DeepSeek model is rejected with HTTP 403 and
   logged as ``status="blocked_provider"`` without touching upstream.
2. Direct upstream connections via ``ProxyHandler({})`` so system HTTP/HTTPS
   proxies (Clash/VPN) can never intercept DeepSeek traffic.
3. Strictly read-only observation: user/tool messages are never rewritten and
   no governance prompts are injected (identical behavior across variants).
4. 1:1 physical request accounting into a thread-safe JSONL log with a
   ``revision=0/lifecycle="pending"`` row persisted before dispatch and a
   ``revision=1/lifecycle="terminal"`` row persisted on completion/error.
   Missing upstream usage is recorded as ``billing_available=False`` with all
   token columns left ``None`` (never silently zero-filled).

Supported routes
----------------
- ``POST /anthropic/v1/messages`` and ``POST /v1/messages`` (Anthropic Messages;
  streaming SSE pass-through and non-streaming JSON).
- ``POST /anthropic/v1/messages/count_tokens`` and ``/v1/messages/count_tokens``
  (transparent un-billed proxy).
- ``POST /v1/chat/completions`` (OpenAI Chat Completions; streaming SSE
  pass-through with forced ``stream_options.include_usage=True``).
- ``POST /v1/responses`` (OpenAI Responses API translated to/from DeepSeek
  Chat Completions request and Responses SSE events).
- ``GET /healthz``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import hashlib
import json
import math
import os
from pathlib import Path
import re
import socket
import sys
import threading
import time
import traceback
from typing import Any, Final
import urllib.error
import urllib.request
import uuid
from urllib.parse import urljoin, urlsplit

ALLOWED_UPSTREAM_HOSTS: Final[frozenset[str]] = frozenset(
    {"api.deepseek.com", "127.0.0.1", "localhost"}
)
ALLOWED_DEEPSEEK_MODELS: Final[frozenset[str]] = frozenset(
    {"deepseek-chat", "deepseek-reasoner", "deepseek-flash", "deepseek-coder"}
)

_BLOCKED_MODEL_MARKERS: Final[tuple[str, ...]] = (
    "claude",
    "anthropic",
    "gpt-",
    "o1",
    "o3",
    "o4",
    "gemini",
)
_MODEL_PREFIXES: Final[tuple[str, ...]] = ("deepseek-official/", "deepseek/")
_TRAILING_MODEL_TAG_RE: Final[re.Pattern[str]] = re.compile(r"\[[^\[\]]*\]$")
_UPSTREAM_TIMEOUT_SECONDS: Final[float] = 600.0
_MAX_UPSTREAM_REQUEST_BYTES: Final[int] = 2_500_000
_USER_AGENT: Final[str] = "rq4-deepseek-gateway-proxy/1.0"
_RESPONSE_TEXT_BLOCK_TYPES: Final[frozenset[str]] = frozenset(
    {"input_text", "output_text", "text"}
)
_RESPONSE_IMAGE_BLOCK_TYPES: Final[frozenset[str]] = frozenset(
    {"input_image", "image", "image_url", "output_image"}
)
_OMITTED_IMAGE_PLACEHOLDER: Final[str] = (
    "[Image omitted: active DeepSeek Chat Completions upstream does not "
    "support multimodal image tool outputs]"
)
_DATA_IMAGE_URI_RE: Final[re.Pattern[str]] = re.compile(
    r"data:image/[a-zA-Z0-9.+-]+;base64,[A-Za-z0-9+/=]{256,}",
    re.IGNORECASE,
)
_BASE64_PAYLOAD_RE: Final[re.Pattern[str]] = re.compile(r"^[A-Za-z0-9+/=\s]+$")
_ENCODED_IMAGE_MIN_CHARS: Final[int] = 256
_ROLE_MAP: Final[dict[str, str]] = {
    "developer": "system",
    "system": "system",
    "user": "user",
    "assistant": "assistant",
}
_LOOPBACK_HOSTS: Final[frozenset[str]] = frozenset({"127.0.0.1", "localhost"})
_TRANSLATION_ANOMALY_KEYS: Final[tuple[str, ...]] = (
    "reordered_tool_results",
    "synthesized_missing_tool_results",
    "dropped_orphaned_tool_results",
    "deduped_tool_results",
)
_TRANSLATION_STATS_KEYS: Final[tuple[str, ...]] = (
    "requests_translated",
    *_TRANSLATION_ANOMALY_KEYS,
)
_TRANSLATION_MEDIA_STATS_KEYS: Final[tuple[str, ...]] = (
    "omitted_image_blocks",
    "omitted_image_bytes",
)
_THINKING_TYPE_ENUM: Final[frozenset[str]] = frozenset(
    {"enabled", "disabled", "adaptive"}
)
_REASONING_EFFORT_ENUM: Final[frozenset[str]] = frozenset(
    {"minimal", "low", "medium", "high", "xhigh", "max", "none", "auto"}
)
_REASONING_SUMMARY_ENUM: Final[frozenset[str]] = frozenset(
    {"auto", "concise", "detailed", "none"}
)
_REDACTED_NON_ENUM_VALUE: Final[str] = "<redacted_non_enum>"
_ALLOWED_ERROR_TOKENS: Final[frozenset[str]] = frozenset(
    {
        # Standard OpenAI / DeepSeek / Anthropic API error types & codes
        "invalid_request_error",
        "authentication_error",
        "permission_error",
        "not_found_error",
        "request_too_large",
        "rate_limit_error",
        "api_error",
        "overloaded_error",
        "server_error",
        "service_unavailable",
        "service_unavailable_error",
        "internal_error",
        "internal_server_error",
        "bad_gateway",
        "gateway_timeout",
        "timeout_error",
        "context_length_exceeded",
        "insufficient_quota",
        "billing_error",
        "model_not_found",
        "invalid_api_key",
        "content_filter",
        "content_policy_violation",
        "conflict_error",
        "unprocessable_entity",
        "too_many_requests",
        # Standard transport / Python exception class names & internal tokens
        "stream_read_error",
        "unknown_error",
        "blocked_provider",
        "URLError",
        "HTTPError",
        "TimeoutError",
        "ConnectionError",
        "ConnectionResetError",
        "ConnectionRefusedError",
        "ConnectionAbortedError",
        "BrokenPipeError",
        "OSError",
        "SSLError",
        "RemoteDisconnected",
        "IncompleteRead",
        "HTTPException",
        "BadStatusLine",
        "socket.timeout",
    }
)
_ALLOWED_USAGE_SCALAR_KEYS: Final[frozenset[str]] = frozenset(
    {
        "prompt_tokens",
        "completion_tokens",
        "total_tokens",
        "input_tokens",
        "output_tokens",
        "reasoning_tokens",
        "prompt_cache_hit_tokens",
        "prompt_cache_miss_tokens",
        "cache_read_input_tokens",
        "cache_creation_input_tokens",
        "cached_tokens",
        "audio_tokens",
        "accepted_prediction_tokens",
        "rejected_prediction_tokens",
    }
)
_ALLOWED_USAGE_NESTED_KEYS: Final[Mapping[str, frozenset[str]]] = {
    "prompt_tokens_details": frozenset(
        {
            "cached_tokens",
            "audio_tokens",
            "cache_read_tokens",
            "cache_write_tokens",
        }
    ),
    "input_tokens_details": frozenset(
        {
            "cached_tokens",
            "audio_tokens",
            "text_tokens",
            "image_tokens",
        }
    ),
    "completion_tokens_details": frozenset(
        {
            "reasoning_tokens",
            "audio_tokens",
            "accepted_prediction_tokens",
            "rejected_prediction_tokens",
        }
    ),
    "output_tokens_details": frozenset(
        {
            "reasoning_tokens",
            "audio_tokens",
            "text_tokens",
        }
    ),
    "cache_creation": frozenset(
        {
            "ephemeral_5m_input_tokens",
            "ephemeral_1h_input_tokens",
        }
    ),
    "server_tool_use": frozenset(
        {
            "web_search_requests",
            "web_fetch_requests",
        }
    ),
}
_RESPONSE_INCOMPLETE_STATUSES: Final[frozenset[str]] = frozenset(
    {"failed", "incomplete", "cancelled"}
)


class ProviderBlockedError(RuntimeError):
    """Raised when a model or upstream host is not an allowed DeepSeek target."""


class GatewayDrainError(RuntimeError):
    """Raised when gateway close cannot prove a drained, frozen billing ledger."""

    def __init__(
        self,
        message: str,
        *,
        remaining_inflight: int = 0,
        pending_attempt_ids: tuple[str, ...] = (),
        terminalization_failed: tuple[str, ...] = (),
        cancelled_attempt_ids: tuple[str, ...] = (),
    ) -> None:
        super().__init__(message)
        self.remaining_inflight = int(remaining_inflight)
        self.pending_attempt_ids = tuple(pending_attempt_ids)
        self.terminalization_failed = tuple(terminalization_failed)
        self.cancelled_attempt_ids = tuple(cancelled_attempt_ids)


# ---------------------------------------------------------------------------
# Pure validation / normalization helpers
# ---------------------------------------------------------------------------


def normalize_deepseek_model(
    model_id: str,
    *,
    allowed_models: frozenset[str] = ALLOWED_DEEPSEEK_MODELS,
) -> str:
    """Normalize a configured DeepSeek model id or raise ``ProviderBlockedError``.

    Strips ``deepseek-official/`` / ``deepseek/`` prefixes and trailing context
    tags such as ``[1m]``. Any model carrying a non-DeepSeek provider marker
    (``claude``, ``anthropic``, ``gpt-``, ``o1``, ``o3``, ``o4``, ``gemini``),
    not starting with ``deepseek``, or outside the frozen ``allowed_models``
    allowlist is rejected.
    """
    if not isinstance(model_id, str) or not model_id.strip():
        raise ProviderBlockedError(
            f"model id must be a non-empty DeepSeek model, got {model_id!r}"
        )
    raw = model_id.strip()
    lowered = raw.casefold()
    for marker in _BLOCKED_MODEL_MARKERS:
        if marker in lowered:
            raise ProviderBlockedError(
                f"provider circuit-breaker blocked non-DeepSeek model {model_id!r}"
            )
    canonical = raw
    for prefix in _MODEL_PREFIXES:
        if canonical.casefold().startswith(prefix):
            canonical = canonical[len(prefix) :].strip()
            break
    canonical = _TRAILING_MODEL_TAG_RE.sub("", canonical).strip()
    if not canonical:
        raise ProviderBlockedError(
            f"empty canonical model id derived from {model_id!r}"
        )
    canon_low = canonical.casefold()
    for marker in _BLOCKED_MODEL_MARKERS:
        if marker in canon_low:
            raise ProviderBlockedError(
                f"provider circuit-breaker blocked non-DeepSeek model {model_id!r}"
            )
    if not canon_low.startswith("deepseek"):
        raise ProviderBlockedError(
            f"provider circuit-breaker blocked non-DeepSeek model {model_id!r}"
        )
    allowed_lower = frozenset(model.casefold() for model in allowed_models)
    if canon_low not in allowed_lower:
        raise ProviderBlockedError(
            f"provider circuit-breaker blocked model {model_id!r} outside the "
            f"frozen DeepSeek allowlist (allowed: {sorted(allowed_lower)})"
        )
    return canon_low


def _validate_upstream_base_url(upstream_base_url: str) -> str:
    if not isinstance(upstream_base_url, str) or not upstream_base_url.strip():
        raise ValueError("upstream_base_url must be a non-empty URL string")
    raw = upstream_base_url.strip()
    parsed = urlsplit(raw)
    if parsed.scheme not in {"http", "https"}:
        raise ValueError(
            f"upstream_base_url must use http or https: {upstream_base_url!r}"
        )
    if parsed.username is not None or parsed.password is not None:
        raise ValueError(
            f"upstream_base_url must not carry credentials: {upstream_base_url!r}"
        )
    hostname = (parsed.hostname or "").casefold()
    if not hostname:
        raise ValueError(f"upstream_base_url missing hostname: {upstream_base_url!r}")
    if hostname not in ALLOWED_UPSTREAM_HOSTS:
        raise ValueError(
            f"upstream host {hostname!r} is not an allowed DeepSeek host "
            f"(allowed: {sorted(ALLOWED_UPSTREAM_HOSTS)})"
        )
    if hostname not in {"127.0.0.1", "localhost"} and parsed.scheme != "https":
        raise ValueError(
            f"remote DeepSeek upstream must use https: {upstream_base_url!r}"
        )
    if parsed.query or parsed.fragment:
        raise ValueError(
            f"upstream_base_url must not carry query/fragment: {upstream_base_url!r}"
        )
    return raw.rstrip("/")


def _is_nonneg_int(value: Any) -> bool:
    return type(value) is int and value >= 0


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _new_attempt_id() -> str:
    return f"att_{uuid.uuid4().hex}"


# ---------------------------------------------------------------------------
# Thinking config / reasoning evidence (never persists plaintext)
# ---------------------------------------------------------------------------


def _normalize_closed_enum(value: Any, allowed: frozenset[str]) -> str | None:
    if not isinstance(value, str):
        return None
    normalized = value.strip().casefold()
    if normalized in allowed:
        return normalized
    return None


def _extract_closed_enum_field(
    mapping: Mapping[str, Any],
    key: str,
    allowed: frozenset[str],
    *,
    redact_unrecognized: bool = False,
) -> tuple[bool, str | None]:
    if key not in mapping:
        return False, None
    normalized = _normalize_closed_enum(mapping.get(key), allowed)
    if normalized is not None:
        return True, normalized
    if redact_unrecognized:
        return True, _REDACTED_NON_ENUM_VALUE
    return False, None


def _extract_thinking_config(
    body: Mapping[str, Any], *, host_protocol: str
) -> dict[str, Any] | None:
    """Extract only structured, non-sensitive thinking/reasoning config fields."""
    config: dict[str, Any] = {}
    if host_protocol == "anthropic_messages":
        thinking = body.get("thinking")
        if isinstance(thinking, Mapping):
            entry: dict[str, Any] = {}
            present, value = _extract_closed_enum_field(
                thinking, "type", _THINKING_TYPE_ENUM
            )
            if present:
                entry["type"] = value
            if "budget_tokens" in thinking and type(thinking["budget_tokens"]) is int:
                entry["budget_tokens"] = thinking["budget_tokens"]
            if entry:
                config["thinking"] = entry
        output_config = body.get("output_config")
        if isinstance(output_config, Mapping):
            present, value = _extract_closed_enum_field(
                output_config, "effort", _REASONING_EFFORT_ENUM
            )
            if present:
                config["output_config"] = {"effort": value}
    elif host_protocol == "openai_responses":
        reasoning = body.get("reasoning")
        if isinstance(reasoning, Mapping):
            entry = {}
            present, value = _extract_closed_enum_field(
                reasoning, "effort", _REASONING_EFFORT_ENUM
            )
            if present:
                entry["effort"] = value
            present, value = _extract_closed_enum_field(
                reasoning,
                "summary",
                _REASONING_SUMMARY_ENUM,
                redact_unrecognized=True,
            )
            if present:
                entry["summary"] = value
            if entry:
                config["reasoning"] = entry
        present, value = _extract_closed_enum_field(
            body, "reasoning_effort", _REASONING_EFFORT_ENUM
        )
        if present:
            config["reasoning_effort"] = value
    elif host_protocol == "openai_chat":
        thinking = body.get("thinking")
        if isinstance(thinking, Mapping):
            entry = {}
            present, value = _extract_closed_enum_field(
                thinking, "type", _THINKING_TYPE_ENUM
            )
            if present:
                entry["type"] = value
            if "budget_tokens" in thinking and type(thinking["budget_tokens"]) is int:
                entry["budget_tokens"] = thinking["budget_tokens"]
            if entry:
                config["thinking"] = entry
        present, value = _extract_closed_enum_field(
            body, "reasoning_effort", _REASONING_EFFORT_ENUM
        )
        if present:
            config["reasoning_effort"] = value
    return config or None


def _collect_reasoning_strings(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, Mapping):
        strings: list[str] = []
        text = value.get("text")
        if isinstance(text, str):
            strings.append(text)
        for key in ("summary", "content"):
            if key in value:
                strings.extend(_collect_reasoning_strings(value[key]))
        return strings
    if isinstance(value, list):
        strings = []
        for item in value:
            strings.extend(_collect_reasoning_strings(item))
        return strings
    return []


def _extract_request_reasoning_evidence(
    body: Mapping[str, Any], *, host_protocol: str
) -> dict[str, Any]:
    """Fingerprint request-side reasoning items without retaining plaintext."""
    thinking_config = _extract_thinking_config(body, host_protocol=host_protocol)
    hasher = hashlib.sha256()
    present = False
    item_count = 0
    chars = 0
    dropped = 0
    if host_protocol == "anthropic_messages":
        messages = body.get("messages")
        if isinstance(messages, list):
            for message in messages:
                if not isinstance(message, Mapping):
                    continue
                if message.get("role") != "assistant":
                    continue
                content = message.get("content")
                if not isinstance(content, list):
                    continue
                for block in content:
                    if not isinstance(block, Mapping):
                        continue
                    block_type = block.get("type")
                    if block_type == "thinking":
                        present = True
                        item_count += 1
                        text = block.get("thinking")
                        if isinstance(text, str) and text:
                            chars += len(text)
                            hasher.update(text.encode("utf-8"))
                    elif block_type == "redacted_thinking":
                        present = True
                        item_count += 1
    elif host_protocol == "openai_chat":
        messages = body.get("messages")
        if isinstance(messages, list):
            for message in messages:
                if not isinstance(message, Mapping):
                    continue
                if message.get("role") != "assistant":
                    continue
                reasoning_content = message.get("reasoning_content")
                if isinstance(reasoning_content, str) and reasoning_content:
                    present = True
                    item_count += 1
                    chars += len(reasoning_content)
                    hasher.update(reasoning_content.encode("utf-8"))
    elif host_protocol == "openai_responses":
        raw_input = body.get("input")
        if isinstance(raw_input, list):
            for item in raw_input:
                if not isinstance(item, Mapping):
                    continue
                if item.get("type") not in {"reasoning", "item_reference"}:
                    continue
                present = True
                item_count += 1
                dropped += 1
                for field in ("summary", "content", "text"):
                    if field not in item:
                        continue
                    for text in _collect_reasoning_strings(item.get(field)):
                        if text:
                            chars += len(text)
                            hasher.update(text.encode("utf-8"))
    return {
        "thinking_config": thinking_config,
        "request_reasoning_present": present,
        "request_reasoning_item_count": item_count,
        "request_reasoning_chars": chars,
        "request_reasoning_sha256": (
            hasher.hexdigest()[:32] if chars > 0 else None
        ),
        "request_reasoning_dropped_in_translation": dropped,
    }


class _UpstreamResponseTracker:
    """Incrementally digest response reasoning and record real upstream IDs."""

    def __init__(self) -> None:
        self._reasoning_hasher = hashlib.sha256()
        self._reasoning_present = False
        self._reasoning_chars = 0
        self.upstream_response_id: str | None = None
        self._batches: list[dict[str, Any]] = []
        self._current_response_id: str | None = None
        self._current_batch: dict[str, Any] | None = None
        self._conflicting_response_ids = False

    def _new_batch(self, response_id: str | None) -> dict[str, Any]:
        batch = {
            "upstream_response_id": response_id,
            "emitted_tool_call_ids": [],
        }
        self._batches.append(batch)
        self._current_batch = batch
        return batch

    def _batch_for(self, response_id: str) -> dict[str, Any] | None:
        for batch in self._batches:
            if batch["upstream_response_id"] == response_id:
                return batch
        return None

    def _ensure_current_batch(self) -> dict[str, Any]:
        if self._current_batch is not None:
            return self._current_batch
        return self._new_batch(self._current_response_id)

    def set_response_id(self, value: Any) -> None:
        if not isinstance(value, str) or not value.strip():
            return
        response_id = value.strip()
        if self._current_response_id is None:
            self._current_response_id = response_id
            if self.upstream_response_id is None:
                self.upstream_response_id = response_id
            if (
                self._current_batch is not None
                and self._current_batch["upstream_response_id"] is None
            ):
                self._current_batch["upstream_response_id"] = response_id
                return
            existing = self._batch_for(response_id)
            if existing is not None:
                self._current_batch = existing
            else:
                self._new_batch(response_id)
            return
        if response_id == self._current_response_id:
            return
        self._conflicting_response_ids = True
        self._current_response_id = response_id
        existing = self._batch_for(response_id)
        if existing is not None:
            self._current_batch = existing
        else:
            self._new_batch(response_id)

    def add_tool_call_id(self, value: Any) -> None:
        if not isinstance(value, str) or not value:
            return
        batch = self._ensure_current_batch()
        ids = batch["emitted_tool_call_ids"]
        if value in ids:
            return
        ids.append(value)

    def set_tool_call_ids(self, values: Any) -> None:
        if self._conflicting_response_ids:
            return
        batch = self._ensure_current_batch()
        if values is None or isinstance(values, (str, bytes)):
            batch["emitted_tool_call_ids"] = []
            return
        batch["emitted_tool_call_ids"] = _dedupe_str_list(values)

    @property
    def emitted_tool_call_ids(self) -> list[str]:
        ids: list[str] = []
        for batch in self._batches:
            ids.extend(batch["emitted_tool_call_ids"])
        return ids

    def response_batches_snapshot(self) -> list[dict[str, Any]]:
        return [
            {
                "upstream_response_id": batch["upstream_response_id"],
                "emitted_tool_call_ids": _dedupe_str_list(
                    batch["emitted_tool_call_ids"]
                ),
            }
            for batch in self._batches
        ]

    def mark_reasoning_present(self) -> None:
        self._reasoning_present = True

    def record_reasoning_text(self, value: Any) -> None:
        if not isinstance(value, str) or not value:
            return
        self._reasoning_present = True
        self._reasoning_chars += len(value)
        self._reasoning_hasher.update(value.encode("utf-8"))

    def response_reasoning_snapshot(self) -> dict[str, Any]:
        return {
            "response_reasoning_present": self._reasoning_present,
            "response_reasoning_chars": self._reasoning_chars,
            "response_reasoning_sha256": (
                self._reasoning_hasher.hexdigest()[:32]
                if self._reasoning_chars > 0
                else None
            ),
        }


def _record_anthropic_content_blocks(
    content: Any, tracker: _UpstreamResponseTracker
) -> None:
    if not isinstance(content, list):
        return
    for block in content:
        if not isinstance(block, Mapping):
            continue
        block_type = block.get("type")
        if block_type == "tool_use":
            tracker.add_tool_call_id(block.get("id"))
        elif block_type == "thinking":
            tracker.mark_reasoning_present()
            tracker.record_reasoning_text(block.get("thinking"))
        elif block_type == "redacted_thinking":
            tracker.mark_reasoning_present()


def _record_anthropic_json_response(
    data: Mapping[str, Any], tracker: _UpstreamResponseTracker
) -> None:
    tracker.set_response_id(data.get("id"))
    _record_anthropic_content_blocks(data.get("content"), tracker)


def _record_anthropic_sse_payload(
    payload: Mapping[str, Any],
    event_type: str | None,
    tracker: _UpstreamResponseTracker,
) -> None:
    if event_type == "message_start":
        message = payload.get("message")
        if isinstance(message, Mapping):
            tracker.set_response_id(message.get("id"))
            _record_anthropic_content_blocks(message.get("content"), tracker)
    elif event_type == "content_block_start":
        block = payload.get("content_block")
        if not isinstance(block, Mapping):
            return
        block_type = block.get("type")
        if block_type == "tool_use":
            tracker.add_tool_call_id(block.get("id"))
        elif block_type == "thinking":
            tracker.mark_reasoning_present()
        elif block_type == "redacted_thinking":
            tracker.mark_reasoning_present()
    elif event_type == "content_block_delta":
        delta = payload.get("delta")
        if isinstance(delta, Mapping) and delta.get("type") == "thinking_delta":
            tracker.record_reasoning_text(delta.get("thinking"))


def _record_chat_tool_call_ids(
    tool_calls: Any, tracker: _UpstreamResponseTracker
) -> None:
    if not isinstance(tool_calls, list):
        return
    for tool_call in tool_calls:
        if isinstance(tool_call, Mapping):
            tracker.add_tool_call_id(tool_call.get("id"))


def _record_chat_json_response(
    data: Mapping[str, Any], tracker: _UpstreamResponseTracker
) -> None:
    tracker.set_response_id(data.get("id"))
    choices = data.get("choices")
    if not isinstance(choices, list):
        return
    for choice in choices:
        if not isinstance(choice, Mapping):
            continue
        message = choice.get("message")
        if not isinstance(message, Mapping):
            continue
        tracker.record_reasoning_text(message.get("reasoning_content"))
        _record_chat_tool_call_ids(message.get("tool_calls"), tracker)


def _record_chat_sse_chunk(
    chunk: Mapping[str, Any], tracker: _UpstreamResponseTracker
) -> None:
    tracker.set_response_id(chunk.get("id"))
    choices = chunk.get("choices")
    if not isinstance(choices, list):
        return
    for choice in choices:
        if not isinstance(choice, Mapping):
            continue
        delta = choice.get("delta")
        if not isinstance(delta, Mapping):
            continue
        tracker.record_reasoning_text(delta.get("reasoning_content"))
        _record_chat_tool_call_ids(delta.get("tool_calls"), tracker)


def _dedupe_str_list(values: Any) -> list[str]:
    if values is None or isinstance(values, (str, bytes)):
        return []
    result: list[str] = []
    seen: set[str] = set()
    for value in values:
        if not isinstance(value, str) or not value or value in seen:
            continue
        seen.add(value)
        result.append(value)
    return result


def _ordered_str_list(values: Any) -> list[str]:
    if values is None or isinstance(values, (str, bytes)):
        return []
    return [
        value for value in values if isinstance(value, str) and value
    ]


def _extract_observed_tool_result_call_ids(
    body: Mapping[str, Any], *, host_protocol: str
) -> list[str]:
    """Collect client-supplied tool-result call IDs before any synthesis."""
    if host_protocol == "anthropic_messages":
        return _iter_anthropic_tool_result_ids(body)
    ids: list[str] = []
    seen: set[str] = set()
    if host_protocol == "openai_chat":
        messages = body.get("messages")
        if not isinstance(messages, list):
            return []
        for message in messages:
            if not isinstance(message, Mapping):
                continue
            if message.get("role") != "tool":
                continue
            call_id = message.get("tool_call_id")
            if not isinstance(call_id, str) or not call_id or call_id in seen:
                continue
            seen.add(call_id)
            ids.append(call_id)
        return ids
    if host_protocol == "openai_responses":
        raw_input = body.get("input")
        if not isinstance(raw_input, list):
            return []
        for item in raw_input:
            if not isinstance(item, Mapping):
                continue
            if item.get("type") not in {
                "function_call_output",
                "custom_tool_call_output",
            }:
                continue
            call_id = item.get("call_id")
            if not isinstance(call_id, str) or not call_id or call_id in seen:
                continue
            seen.add(call_id)
            ids.append(call_id)
        return ids
    return []


def _compose_reasoning_evidence(
    request_evidence: Mapping[str, Any] | None,
    response_evidence: Mapping[str, Any] | None,
) -> dict[str, Any]:
    req = request_evidence if isinstance(request_evidence, Mapping) else {}
    resp = response_evidence if isinstance(response_evidence, Mapping) else {}
    thinking_config = req.get("thinking_config")
    return {
        "thinking_config": (
            dict(thinking_config) if isinstance(thinking_config, Mapping) else None
        ),
        "request_reasoning_present": bool(
            req.get("request_reasoning_present", False)
        ),
        "request_reasoning_item_count": int(
            req.get("request_reasoning_item_count", 0) or 0
        ),
        "request_reasoning_chars": int(
            req.get("request_reasoning_chars", 0) or 0
        ),
        "request_reasoning_sha256": req.get("request_reasoning_sha256"),
        "request_reasoning_dropped_in_translation": int(
            req.get("request_reasoning_dropped_in_translation", 0) or 0
        ),
        "response_reasoning_present": bool(
            resp.get("response_reasoning_present", False)
        ),
        "response_reasoning_chars": int(
            resp.get("response_reasoning_chars", 0) or 0
        ),
        "response_reasoning_sha256": resp.get("response_reasoning_sha256"),
    }


def _build_evidence_fields(
    *,
    status: str,
    request_reasoning: Mapping[str, Any] | None,
    response_tracker: _UpstreamResponseTracker | None,
    observed_tool_result_call_ids: Any = None,
    synthesized_missing_tool_call_ids: Any = None,
) -> dict[str, Any]:
    response_reasoning = (
        response_tracker.response_reasoning_snapshot()
        if response_tracker is not None
        else None
    )
    conflicting_response_ids = bool(
        response_tracker is not None
        and response_tracker._conflicting_response_ids
    )
    captured_id = (
        response_tracker.upstream_response_id
        if response_tracker is not None
        else None
    )
    if (
        status == "completed"
        and not conflicting_response_ids
        and isinstance(captured_id, str)
        and captured_id.strip()
    ):
        upstream_response_id: str | None = captured_id
    else:
        upstream_response_id = None
    emitted_ids = (
        list(response_tracker.emitted_tool_call_ids)
        if response_tracker is not None
        else []
    )
    response_batches = (
        response_tracker.response_batches_snapshot()
        if response_tracker is not None
        else []
    )
    synthesized_ids = _ordered_str_list(synthesized_missing_tool_call_ids)
    response_call_batch: dict[str, Any] = {
        "upstream_response_id": upstream_response_id,
        "decision_batch_id": upstream_response_id,
        "emitted_tool_call_ids": _dedupe_str_list(emitted_ids),
        "observed_tool_result_call_ids": _dedupe_str_list(
            observed_tool_result_call_ids
        ),
    }
    if status != "completed" or conflicting_response_ids:
        response_call_batch["response_batches"] = response_batches
    return {
        "reasoning_evidence": _compose_reasoning_evidence(
            request_reasoning, response_reasoning
        ),
        "upstream_response_id": upstream_response_id,
        "response_call_batch": response_call_batch,
        "has_synthesized_empty_tool_result": len(synthesized_ids) > 0,
        "synthesized_missing_tool_call_ids": synthesized_ids,
    }


# ---------------------------------------------------------------------------
# Usage extraction (explicit four-column token accounting)
# ---------------------------------------------------------------------------


def _missing_usage_fields() -> dict[str, Any]:
    return {
        "billing_available": False,
        "cache_miss_tokens": None,
        "cache_read_tokens": None,
        "cache_write_tokens": None,
        "completion_tokens": None,
        "prompt_tokens": None,
        "total_tokens": None,
        "reasoning_tokens": None,
    }


def _extract_anthropic_usage(raw_usage: Mapping[str, Any] | None) -> dict[str, Any]:
    """Map Anthropic usage semantics onto the mutually exclusive token columns.

    Anthropic ``input_tokens`` is uncached input (``cache_miss_tokens``),
    ``cache_read_input_tokens`` is ``cache_read_tokens``,
    ``cache_creation_input_tokens`` is ``cache_write_tokens`` (default 0),
    and ``output_tokens`` is ``completion_tokens``. Therefore
    ``input_includes_cache`` is ``False`` for Anthropic routes.
    """
    if not isinstance(raw_usage, Mapping):
        return _missing_usage_fields()
    input_tokens = raw_usage.get("input_tokens")
    output_tokens = raw_usage.get("output_tokens")
    if not _is_nonneg_int(input_tokens) or not _is_nonneg_int(output_tokens):
        return _missing_usage_fields()
    cache_read = raw_usage.get("cache_read_input_tokens")
    if cache_read is None:
        cache_read = 0
    if not _is_nonneg_int(cache_read):
        return _missing_usage_fields()
    cache_write = raw_usage.get("cache_creation_input_tokens")
    if cache_write is None:
        cache_write = 0
    if not _is_nonneg_int(cache_write):
        return _missing_usage_fields()
    cache_miss = input_tokens
    prompt_tokens = cache_miss + cache_read
    total_tokens = prompt_tokens + output_tokens
    reasoning_tokens: int | None = None
    details = raw_usage.get("output_tokens_details")
    if isinstance(details, Mapping) and _is_nonneg_int(details.get("reasoning_tokens")):
        reasoning_tokens = details["reasoning_tokens"]
    elif _is_nonneg_int(raw_usage.get("reasoning_tokens")):
        reasoning_tokens = raw_usage["reasoning_tokens"]
    return {
        "billing_available": True,
        "cache_miss_tokens": cache_miss,
        "cache_read_tokens": cache_read,
        "cache_write_tokens": cache_write,
        "completion_tokens": output_tokens,
        "prompt_tokens": prompt_tokens,
        "total_tokens": total_tokens,
        "reasoning_tokens": reasoning_tokens,
    }


def _extract_chat_usage(raw_usage: Mapping[str, Any] | None) -> dict[str, Any]:
    """Extract DeepSeek/OpenAI Chat Completions usage into the four columns.

    DeepSeek reports ``prompt_cache_hit_tokens`` / ``prompt_cache_miss_tokens``;
    ``prompt_tokens`` includes cached tokens so ``input_includes_cache`` is
    ``True`` for OpenAI Chat and Responses routes.
    """
    if not isinstance(raw_usage, Mapping):
        return _missing_usage_fields()
    prompt_tok = raw_usage.get("prompt_tokens")
    if prompt_tok is None:
        prompt_tok = raw_usage.get("input_tokens")
    completion_tok = raw_usage.get("completion_tokens")
    if completion_tok is None:
        completion_tok = raw_usage.get("output_tokens")
    if not _is_nonneg_int(prompt_tok) or not _is_nonneg_int(completion_tok):
        return _missing_usage_fields()
    cache_read = raw_usage.get("prompt_cache_hit_tokens")
    if cache_read is None:
        details = raw_usage.get("prompt_tokens_details")
        if isinstance(details, Mapping):
            cache_read = details.get("cached_tokens")
    if cache_read is None:
        cache_read = 0
    if not _is_nonneg_int(cache_read):
        return _missing_usage_fields()
    cache_miss = raw_usage.get("prompt_cache_miss_tokens")
    if cache_miss is None:
        cache_miss = max(0, int(prompt_tok) - int(cache_read))
    if not _is_nonneg_int(cache_miss):
        return _missing_usage_fields()
    cache_write = 0
    prompt_total = int(cache_miss) + int(cache_read)
    total_tokens = prompt_total + int(completion_tok)
    reasoning_tokens: int | None = None
    comp_details = raw_usage.get("completion_tokens_details")
    if isinstance(comp_details, Mapping) and _is_nonneg_int(
        comp_details.get("reasoning_tokens")
    ):
        reasoning_tokens = comp_details["reasoning_tokens"]
    elif _is_nonneg_int(raw_usage.get("reasoning_tokens")):
        reasoning_tokens = raw_usage["reasoning_tokens"]
    return {
        "billing_available": True,
        "cache_miss_tokens": int(cache_miss),
        "cache_read_tokens": int(cache_read),
        "cache_write_tokens": cache_write,
        "completion_tokens": int(completion_tok),
        "prompt_tokens": prompt_total,
        "total_tokens": total_tokens,
        "reasoning_tokens": reasoning_tokens,
    }


def _responses_usage_from_fields(
    usage_fields: Mapping[str, Any],
) -> dict[str, Any] | None:
    if not usage_fields.get("billing_available"):
        return None
    prompt_tokens = int(usage_fields["prompt_tokens"])
    cache_read = int(usage_fields["cache_read_tokens"])
    completion_tokens = int(usage_fields["completion_tokens"])
    reasoning_raw = usage_fields.get("reasoning_tokens")
    reasoning_tokens = (
        int(reasoning_raw)
        if isinstance(reasoning_raw, int) and not isinstance(reasoning_raw, bool)
        else 0
    )
    return {
        "input_tokens": prompt_tokens,
        "input_tokens_details": {"cached_tokens": cache_read},
        "output_tokens": completion_tokens,
        "output_tokens_details": {"reasoning_tokens": reasoning_tokens},
        "total_tokens": prompt_tokens + completion_tokens,
    }


def _merge_usage(target: dict[str, Any], source: Mapping[str, Any]) -> None:
    for key, value in source.items():
        if value is not None:
            target[key] = value


def _sanitize_raw_usage(
    raw_usage: Mapping[str, Any] | None,
) -> dict[str, Any] | None:
    """Keep only allowlisted numeric token counters and nested counter mappings."""
    if not isinstance(raw_usage, Mapping):
        return None
    sanitized: dict[str, Any] = {}
    for key, value in raw_usage.items():
        if not isinstance(key, str):
            continue
        if key in _ALLOWED_USAGE_SCALAR_KEYS:
            if _is_number(value):
                sanitized[key] = value
            continue
        allowed_nested = _ALLOWED_USAGE_NESTED_KEYS.get(key)
        if allowed_nested is not None and isinstance(value, Mapping):
            nested: dict[str, Any] = {}
            for nested_key, nested_value in value.items():
                if (
                    isinstance(nested_key, str)
                    and nested_key in allowed_nested
                    and _is_number(nested_value)
                ):
                    nested[nested_key] = nested_value
            if nested:
                sanitized[key] = nested
    return sanitized or None


# ---------------------------------------------------------------------------
# OpenAI Responses -> DeepSeek Chat Completions request translation
# ---------------------------------------------------------------------------


def _extract_responses_message_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, Mapping):
        btype = content.get("type")
        if (btype in _RESPONSE_TEXT_BLOCK_TYPES or btype is None) and isinstance(
            content.get("text"), str
        ):
            return str(content["text"])
        return ""
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
                continue
            if isinstance(block, Mapping):
                btype = block.get("type")
                if btype in _RESPONSE_TEXT_BLOCK_TYPES or btype is None:
                    text = block.get("text")
                    if isinstance(text, str):
                        parts.append(text)
        return "\n".join(parts)
    if content is None:
        return ""
    return json.dumps(content, ensure_ascii=False)


def _collect_nested_strings(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, Mapping):
        collected: list[str] = []
        for item in value.values():
            collected.extend(_collect_nested_strings(item))
        return collected
    if isinstance(value, list):
        collected = []
        for item in value:
            collected.extend(_collect_nested_strings(item))
        return collected
    return []


def _record_omitted_image_stats(
    stats: dict[str, int] | None, *, blocks: int, encoded_bytes: int
) -> None:
    if stats is None or blocks <= 0:
        return
    stats["omitted_image_blocks"] = (
        int(stats.get("omitted_image_blocks", 0)) + blocks
    )
    stats["omitted_image_bytes"] = (
        int(stats.get("omitted_image_bytes", 0)) + max(0, encoded_bytes)
    )


def _redact_data_image_uris(text: str) -> tuple[str, int, int]:
    matches = list(_DATA_IMAGE_URI_RE.finditer(text))
    if not matches:
        return text, 0, 0
    parts: list[str] = []
    last_end = 0
    total_bytes = 0
    for match in matches:
        parts.append(text[last_end : match.start()])
        parts.append(_OMITTED_IMAGE_PLACEHOLDER)
        total_bytes += len(match.group(0))
        last_end = match.end()
    parts.append(text[last_end:])
    return "".join(parts), len(matches), total_bytes


def _encoded_image_bytes(value: Any) -> int:
    total = 0
    for text in _collect_nested_strings(value):
        matches = _DATA_IMAGE_URI_RE.findall(text)
        if matches:
            total += sum(len(match) for match in matches)
            continue
        compact = "".join(text.split())
        if (
            len(compact) >= _ENCODED_IMAGE_MIN_CHARS
            and _BASE64_PAYLOAD_RE.match(compact) is not None
        ):
            total += len(compact)
        elif (
            text.strip().lower().startswith("data:image/")
            and ";base64," in text.lower()
        ):
            total += len(text)
    return total


def _source_looks_like_image_data(source: Mapping[str, Any]) -> bool:
    data = source.get("data")
    if not isinstance(data, str) or not data:
        return False
    stripped = data.strip()
    if stripped.lower().startswith("data:image/"):
        return True
    media_type = source.get("media_type")
    if isinstance(media_type, str) and media_type.strip().lower().startswith(
        "image/"
    ):
        return True
    source_type = source.get("type")
    if isinstance(source_type, str) and source_type.strip().lower() == "base64":
        compact = "".join(stripped.split())
        return _BASE64_PAYLOAD_RE.match(compact) is not None
    return False


def _is_image_block(value: Any) -> bool:
    if not isinstance(value, Mapping):
        return False
    block_type = value.get("type")
    if isinstance(block_type, str) and block_type in _RESPONSE_IMAGE_BLOCK_TYPES:
        return True
    if "image_url" in value:
        return True
    source = value.get("source")
    if isinstance(source, Mapping) and _source_looks_like_image_data(source):
        return True
    return False


def _sanitize_tool_output_value(
    value: Any, *, stats: dict[str, int] | None = None
) -> Any:
    if isinstance(value, str):
        redacted, blocks, encoded_bytes = _redact_data_image_uris(value)
        _record_omitted_image_stats(
            stats, blocks=blocks, encoded_bytes=encoded_bytes
        )
        return redacted
    if isinstance(value, Mapping):
        if _is_image_block(value):
            _record_omitted_image_stats(
                stats, blocks=1, encoded_bytes=_encoded_image_bytes(value)
            )
            return _OMITTED_IMAGE_PLACEHOLDER
        return {
            key: _sanitize_tool_output_value(item, stats=stats)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [_sanitize_tool_output_value(item, stats=stats) for item in value]
    return value


def _stringify_tool_output(
    output: Any, *, stats: dict[str, int] | None = None
) -> str:
    if output is None:
        return ""
    if isinstance(output, str):
        redacted, blocks, encoded_bytes = _redact_data_image_uris(output)
        _record_omitted_image_stats(
            stats, blocks=blocks, encoded_bytes=encoded_bytes
        )
        return redacted
    if isinstance(output, list):
        parts: list[str] = []
        for item in output:
            if isinstance(item, str):
                redacted, blocks, encoded_bytes = _redact_data_image_uris(item)
                _record_omitted_image_stats(
                    stats, blocks=blocks, encoded_bytes=encoded_bytes
                )
                parts.append(redacted)
                continue
            if (
                isinstance(item, Mapping)
                and (item.get("type") in _RESPONSE_TEXT_BLOCK_TYPES or item.get("type") is None)
                and isinstance(item.get("text"), str)
            ):
                redacted, blocks, encoded_bytes = _redact_data_image_uris(
                    str(item["text"])
                )
                _record_omitted_image_stats(
                    stats, blocks=blocks, encoded_bytes=encoded_bytes
                )
                parts.append(redacted)
                continue
            sanitized = _sanitize_tool_output_value(item, stats=stats)
            if isinstance(sanitized, str):
                parts.append(sanitized)
            else:
                parts.append(json.dumps(sanitized, ensure_ascii=False))
        return "\n".join(parts)
    if isinstance(output, Mapping):
        sanitized = _sanitize_tool_output_value(output, stats=stats)
        if isinstance(sanitized, str):
            return sanitized
        return json.dumps(sanitized, ensure_ascii=False)
    return str(output)


def _serialize_call_arguments(value: Any) -> str:
    if isinstance(value, str):
        return value
    if value is None:
        return "{}"
    return json.dumps(value, ensure_ascii=False)


def _translate_tool_call_item(item: Mapping[str, Any]) -> dict[str, Any] | None:
    item_type = item.get("type")
    name = item.get("name")
    if not isinstance(name, str) or not name:
        return None
    call_id = item.get("call_id")
    if not isinstance(call_id, str) or not call_id:
        alt_id = item.get("id")
        call_id = (
            alt_id if isinstance(alt_id, str) and alt_id else f"call_{uuid.uuid4().hex[:24]}"
        )
    if item_type == "custom_tool_call":
        input_value = item.get("input")
        arguments = json.dumps(
            {"input": input_value if input_value is not None else ""},
            ensure_ascii=False,
        )
    else:
        arguments = _serialize_call_arguments(item.get("arguments"))
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": arguments},
    }


def _translate_tool_output_item(
    item: Mapping[str, Any], *, stats: dict[str, int] | None = None
) -> dict[str, Any] | None:
    call_id = item.get("call_id")
    if not isinstance(call_id, str) or not call_id:
        alt_id = item.get("id")
        call_id = alt_id if isinstance(alt_id, str) and alt_id else ""
    if not call_id:
        return None
    return {
        "role": "tool",
        "tool_call_id": call_id,
        "content": _stringify_tool_output(item.get("output"), stats=stats),
    }


def _append_assistant_tool_call(
    messages: list[dict[str, Any]], call: dict[str, Any]
) -> None:
    if messages and messages[-1].get("role") == "assistant":
        last = messages[-1]
        existing = last.get("tool_calls")
        if isinstance(existing, list):
            existing.append(call)
        elif existing is None:
            last["tool_calls"] = [call]
        else:
            last["tool_calls"] = [call]
        return
    messages.append({"role": "assistant", "content": None, "tool_calls": [call]})


def _translate_tools(raw_tools: Any) -> list[dict[str, Any]]:
    if not isinstance(raw_tools, list):
        return []
    converted: list[dict[str, Any]] = []
    for tool in raw_tools:
        if not isinstance(tool, Mapping):
            continue
        tool_type = tool.get("type")
        if tool_type == "function":
            source: Mapping[str, Any] = tool
            nested = tool.get("function")
            if "name" not in tool and isinstance(nested, Mapping):
                source = nested
            name = source.get("name")
            if not isinstance(name, str) or not name:
                continue
            description = source.get("description")
            if not isinstance(description, str):
                description = "" if description is None else str(description)
            parameters = source.get("parameters")
            if isinstance(parameters, Mapping):
                parameters_out = dict(parameters)
            else:
                parameters_out = {"type": "object", "properties": {}}
            converted.append(
                {
                    "type": "function",
                    "function": {
                        "name": name,
                        "description": description,
                        "parameters": parameters_out,
                    },
                }
            )
        elif tool_type == "custom":
            name = tool.get("name")
            if not isinstance(name, str) or not name:
                continue
            description = tool.get("description")
            if not isinstance(description, str):
                description = "" if description is None else str(description)
            converted.append(
                {
                    "type": "function",
                    "function": {
                        "name": name,
                        "description": description,
                        "parameters": {
                            "type": "object",
                            "properties": {"input": {"type": "string"}},
                            "required": ["input"],
                        },
                    },
                }
            )
        # Other Responses tool types (web_search, namespace, file_search,
        # computer_use_preview, ...) are intentionally skipped.
    return converted


def _translate_tool_choice(raw_choice: Any) -> Any:
    if isinstance(raw_choice, str):
        if raw_choice in {"auto", "none", "required"}:
            return raw_choice
        return None
    if isinstance(raw_choice, Mapping):
        if raw_choice.get("type") == "function":
            name = raw_choice.get("name")
            if not isinstance(name, str) or not name:
                nested = raw_choice.get("function")
                if isinstance(nested, Mapping):
                    name = nested.get("name")
            if isinstance(name, str) and name:
                return {"type": "function", "function": {"name": name}}
    return None


def _normalize_tool_call_adjacency(
    messages: list[dict[str, Any]],
    *,
    stats: dict[str, int] | None = None,
    synthesized_call_ids_out: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Keep every assistant ``tool_calls`` turn strictly adjacent to its outputs.

    OpenAI Responses input allows clients such as Codex to interleave hook
    feedback (``developer``/``user`` messages carrying e.g. ``PostToolUse``
    ``additionalContext``) between ``function_call`` items and their
    ``function_call_output`` items. DeepSeek Chat Completions instead requires
    every ``role="tool"`` response for an assistant ``tool_calls`` message to
    immediately follow that assistant message. This helper:

    - emits the assistant message followed immediately by its matching
      ``role="tool"`` messages in ``tool_calls`` order, looking ahead even
      across interleaved non-tool messages;
    - synthesizes an empty ``role="tool"`` response for any declared tool call
      that has no matching output anywhere later;
    - preserves every interleaved non-tool message in its original relative
      order right after the tool responses;
    - drops orphaned ``role="tool"`` messages not declared by a preceding
      assistant ``tool_calls`` turn.

    When ``stats`` is provided, anomaly counters are added under the keys in
    ``_TRANSLATION_ANOMALY_KEYS`` (existing keys are preserved and incremented).
    """
    if stats is not None:
        for key in _TRANSLATION_ANOMALY_KEYS:
            stats.setdefault(key, 0)
    reordered_tool_results = 0
    synthesized_missing_tool_results = 0
    dropped_orphaned_tool_results = 0
    deduped_tool_results = 0
    matched_call_ids: set[str] = set()
    normalized: list[dict[str, Any]] = []
    consumed: set[int] = set()
    total = len(messages)
    for index, message in enumerate(messages):
        if index in consumed:
            continue
        if not isinstance(message, Mapping):
            normalized.append(message)
            continue
        role = message.get("role")
        if role == "assistant":
            tool_calls = message.get("tool_calls")
            if isinstance(tool_calls, list) and tool_calls:
                expected_ids = [
                    tc["id"]
                    for tc in tool_calls
                    if isinstance(tc, Mapping)
                    and isinstance(tc.get("id"), str)
                    and tc.get("id")
                ]
                if expected_ids:
                    expected_set = set(expected_ids)
                    matched: dict[str, dict[str, Any]] = {}
                    saw_interleaved_non_tool = False
                    for later_index in range(index + 1, total):
                        if later_index in consumed:
                            continue
                        later = messages[later_index]
                        if not isinstance(later, Mapping):
                            saw_interleaved_non_tool = True
                            continue
                        if later.get("role") != "tool":
                            saw_interleaved_non_tool = True
                            continue
                        call_id = later.get("tool_call_id")
                        if (
                            isinstance(call_id, str)
                            and call_id in expected_set
                            and call_id not in matched
                        ):
                            matched[call_id] = later
                            matched_call_ids.add(call_id)
                            consumed.add(later_index)
                            if saw_interleaved_non_tool:
                                reordered_tool_results += 1
                    normalized.append(message)
                    for call_id in expected_ids:
                        tool_message = matched.get(call_id)
                        if tool_message is not None:
                            normalized.append(tool_message)
                        else:
                            normalized.append(
                                {
                                    "role": "tool",
                                    "tool_call_id": call_id,
                                    "content": "",
                                }
                            )
                            synthesized_missing_tool_results += 1
                            if synthesized_call_ids_out is not None:
                                synthesized_call_ids_out.append(call_id)
                    continue
            normalized.append(message)
            continue
        if role == "tool":
            # Unconsumed tool messages are orphaned (never declared by a
            # preceding assistant.tool_calls) or duplicates for an already
            # matched call_id; drop them so DeepSeek never sees an unmatched
            # tool response.
            call_id = message.get("tool_call_id")
            if isinstance(call_id, str) and call_id in matched_call_ids:
                deduped_tool_results += 1
            else:
                dropped_orphaned_tool_results += 1
            continue
        normalized.append(message)
    if stats is not None:
        stats["reordered_tool_results"] += reordered_tool_results
        stats["synthesized_missing_tool_results"] += synthesized_missing_tool_results
        stats["dropped_orphaned_tool_results"] += dropped_orphaned_tool_results
        stats["deduped_tool_results"] += deduped_tool_results
    return normalized


def translate_responses_request_to_chat(
    body: Mapping[str, Any],
    *,
    allowed_models: frozenset[str] = ALLOWED_DEEPSEEK_MODELS,
    stats_out: dict[str, int] | None = None,
    translation_meta_out: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Translate an OpenAI Responses API request body into DeepSeek Chat Completions."""
    if not isinstance(body, Mapping):
        raise ValueError("responses request body must be a JSON object")
    canonical_model = normalize_deepseek_model(
        body.get("model"),  # type: ignore[arg-type]
        allowed_models=allowed_models,
    )

    messages: list[dict[str, Any]] = []
    dropped_reasoning_items = 0
    synthesized_missing_tool_call_ids: list[str] = []
    instructions = body.get("instructions")
    if isinstance(instructions, str) and instructions.strip():
        messages.append({"role": "system", "content": instructions})

    raw_input = body.get("input")
    if isinstance(raw_input, str):
        if raw_input != "":
            messages.append({"role": "user", "content": raw_input})
    elif isinstance(raw_input, list):
        for item in raw_input:
            if isinstance(item, str):
                if item != "":
                    messages.append({"role": "user", "content": item})
                continue
            if not isinstance(item, Mapping):
                continue
            item_type = item.get("type")
            role = item.get("role")
            if item_type == "message" or (
                item_type is None and isinstance(role, str)
            ):
                mapped_role = _ROLE_MAP.get(role) if isinstance(role, str) else None
                if mapped_role is None:
                    continue
                text = _extract_responses_message_text(item.get("content"))
                if not text:
                    continue
                messages.append({"role": mapped_role, "content": text})
                continue
            if item_type in {"function_call", "custom_tool_call"}:
                call = _translate_tool_call_item(item)
                if call is not None:
                    _append_assistant_tool_call(messages, call)
                continue
            if item_type in {"function_call_output", "custom_tool_call_output"}:
                tool_message = _translate_tool_output_item(item, stats=stats_out)
                if tool_message is not None:
                    messages.append(tool_message)
                continue
            if item_type in {"reasoning", "item_reference"}:
                dropped_reasoning_items += 1
                continue
            # Unknown Responses item types are safely ignored.

    messages = _normalize_tool_call_adjacency(
        messages,
        stats=stats_out,
        synthesized_call_ids_out=synthesized_missing_tool_call_ids,
    )
    if translation_meta_out is not None:
        translation_meta_out["synthesized_missing_tool_call_ids"] = list(
            synthesized_missing_tool_call_ids
        )
        translation_meta_out["dropped_reasoning_items"] = dropped_reasoning_items

    chat_body: dict[str, Any] = {"model": canonical_model, "messages": messages}
    tools = _translate_tools(body.get("tools"))
    if tools:
        chat_body["tools"] = tools
        tool_choice = _translate_tool_choice(body.get("tool_choice"))
        if tool_choice is not None:
            chat_body["tool_choice"] = tool_choice

    max_output_tokens = body.get("max_output_tokens")
    if type(max_output_tokens) is int and max_output_tokens > 0:
        chat_body["max_tokens"] = max_output_tokens
    for passthrough_key in ("temperature", "top_p"):
        value = body.get(passthrough_key)
        if value is not None and _is_number(value):
            chat_body[passthrough_key] = value
    if "parallel_tool_calls" in body and body.get("parallel_tool_calls") is not None:
        chat_body["parallel_tool_calls"] = body["parallel_tool_calls"]

    stream_requested = body.get("stream", True) is not False
    chat_body["stream"] = stream_requested
    if stream_requested:
        chat_body["stream_options"] = {"include_usage": True}
    return chat_body


# ---------------------------------------------------------------------------
# Responses API response object + SSE event translator
# ---------------------------------------------------------------------------


def _make_responses_object(
    *,
    resp_id: str,
    created_at: int,
    model: str,
    status: str,
    output: list[dict[str, Any]],
    usage: dict[str, Any] | None = None,
    error: dict[str, Any] | None = None,
    instructions: str | None = None,
    max_output_tokens: int | None = None,
    temperature: float | None = None,
    top_p: float | None = None,
    parallel_tool_calls: bool = True,
) -> dict[str, Any]:
    return {
        "id": resp_id,
        "object": "response",
        "created_at": created_at,
        "status": status,
        "error": error,
        "incomplete_details": None,
        "instructions": instructions,
        "max_output_tokens": max_output_tokens,
        "model": model,
        "output": output,
        "parallel_tool_calls": parallel_tool_calls,
        "previous_response_id": None,
        "reasoning": {"effort": None, "summary": None},
        "store": False,
        "temperature": temperature,
        "text": {"format": {"type": "text"}},
        "tool_choice": "auto",
        "tools": [],
        "top_p": top_p,
        "truncation": "disabled",
        "usage": usage,
        "user": None,
        "metadata": {},
    }


def _chat_content_to_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, Mapping) and isinstance(block.get("text"), str):
                parts.append(str(block["text"]))
        return "\n".join(parts)
    if content is None:
        return ""
    return str(content)


def _chat_completion_to_response(
    data: Mapping[str, Any],
    *,
    model: str,
    instructions: str | None,
    max_output_tokens: int | None,
    temperature: float | None,
    top_p: float | None,
    parallel_tool_calls: bool,
    usage: dict[str, Any] | None,
) -> dict[str, Any]:
    output_items: list[dict[str, Any]] = []
    choices = data.get("choices")
    if isinstance(choices, list) and choices and isinstance(choices[0], Mapping):
        message = choices[0].get("message")
        if isinstance(message, Mapping):
            text = _chat_content_to_text(message.get("content"))
            if text:
                output_items.append(
                    {
                        "id": f"msg_{uuid.uuid4().hex[:24]}",
                        "type": "message",
                        "role": "assistant",
                        "status": "completed",
                        "content": [
                            {"type": "output_text", "text": text, "annotations": []}
                        ],
                    }
                )
            tool_calls = message.get("tool_calls")
            if isinstance(tool_calls, list):
                for tool_call in tool_calls:
                    if not isinstance(tool_call, Mapping):
                        continue
                    func = tool_call.get("function")
                    func_map = func if isinstance(func, Mapping) else {}
                    name_val = func_map.get("name")
                    name = name_val if isinstance(name_val, str) else ""
                    args_val = func_map.get("arguments")
                    if isinstance(args_val, str):
                        args_str = args_val
                    elif args_val is None:
                        args_str = ""
                    else:
                        args_str = json.dumps(args_val, ensure_ascii=False)
                    tc_id = tool_call.get("id")
                    call_id = (
                        tc_id
                        if isinstance(tc_id, str) and tc_id
                        else f"call_{uuid.uuid4().hex[:24]}"
                    )
                    output_items.append(
                        {
                            "id": f"fc_{uuid.uuid4().hex[:24]}",
                            "type": "function_call",
                            "call_id": call_id,
                            "name": name,
                            "arguments": args_str,
                            "status": "completed",
                        }
                    )
    return _make_responses_object(
        resp_id=f"resp_{uuid.uuid4().hex[:24]}",
        created_at=int(time.time()),
        model=model,
        status="completed",
        output=output_items,
        usage=usage,
        error=None,
        instructions=instructions,
        max_output_tokens=max_output_tokens,
        temperature=temperature,
        top_p=top_p,
        parallel_tool_calls=parallel_tool_calls,
    )


class _ResponsesEventTranslator:
    """Translate DeepSeek Chat Completions SSE chunks into Responses SSE events."""

    def __init__(
        self,
        emit_event: Callable[[str, Mapping[str, Any]], None],
        *,
        model: str,
        instructions: str | None = None,
        max_output_tokens: int | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
        parallel_tool_calls: bool = True,
    ) -> None:
        self._emit = emit_event
        self._model = model
        self._instructions = instructions
        self._max_output_tokens = max_output_tokens
        self._temperature = temperature
        self._top_p = top_p
        self._parallel_tool_calls = parallel_tool_calls
        self._resp_id = f"resp_{uuid.uuid4().hex[:24]}"
        self._created_at = int(time.time())
        self._next_output_index = 0
        self._completed_items: dict[int, dict[str, Any]] = {}
        self._text_open: dict[str, Any] | None = None
        self._tool_states: dict[int, dict[str, Any]] = {}
        self._finished = False

    def _base_response(
        self,
        status: str,
        output: list[dict[str, Any]],
        *,
        usage: dict[str, Any] | None = None,
        error: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        return _make_responses_object(
            resp_id=self._resp_id,
            created_at=self._created_at,
            model=self._model,
            status=status,
            output=output,
            usage=usage,
            error=error,
            instructions=self._instructions,
            max_output_tokens=self._max_output_tokens,
            temperature=self._temperature,
            top_p=self._top_p,
            parallel_tool_calls=self._parallel_tool_calls,
        )

    def emit_created(self) -> None:
        response_obj = self._base_response("in_progress", [])
        self._emit("response.created", {"response": response_obj})
        self._emit("response.in_progress", {"response": response_obj})

    def process_chat_chunk(self, chunk: Mapping[str, Any]) -> None:
        choices = chunk.get("choices")
        if not isinstance(choices, list):
            return
        for choice in choices:
            if not isinstance(choice, Mapping):
                continue
            delta = choice.get("delta")
            if not isinstance(delta, Mapping):
                continue
            content = delta.get("content")
            if isinstance(content, str) and content:
                self._emit_text_delta(content)
            tool_calls = delta.get("tool_calls")
            if isinstance(tool_calls, list):
                for tool_call in tool_calls:
                    if isinstance(tool_call, Mapping):
                        self._process_tool_call_delta(tool_call)

    def _emit_text_delta(self, delta: str) -> None:
        if self._text_open is None:
            output_index = self._next_output_index
            self._next_output_index += 1
            item_id = f"msg_{uuid.uuid4().hex[:24]}"
            self._text_open = {
                "item_id": item_id,
                "output_index": output_index,
                "parts": [],
            }
            self._emit(
                "response.output_item.added",
                {
                    "output_index": output_index,
                    "item": {
                        "id": item_id,
                        "type": "message",
                        "role": "assistant",
                        "status": "in_progress",
                        "content": [],
                    },
                },
            )
            self._emit(
                "response.content_part.added",
                {
                    "item_id": item_id,
                    "output_index": output_index,
                    "content_index": 0,
                    "part": {"type": "output_text", "text": "", "annotations": []},
                },
            )
        state = self._text_open
        state["parts"].append(delta)
        self._emit(
            "response.output_text.delta",
            {
                "item_id": state["item_id"],
                "output_index": state["output_index"],
                "content_index": 0,
                "delta": delta,
                "logprobs": [],
            },
        )

    def _close_text_item(self) -> None:
        if self._text_open is None:
            return
        state = self._text_open
        item_id = state["item_id"]
        output_index = state["output_index"]
        full_text = "".join(state["parts"])
        self._emit(
            "response.output_text.done",
            {
                "item_id": item_id,
                "output_index": output_index,
                "content_index": 0,
                "text": full_text,
                "logprobs": [],
            },
        )
        part = {"type": "output_text", "text": full_text, "annotations": []}
        self._emit(
            "response.content_part.done",
            {
                "item_id": item_id,
                "output_index": output_index,
                "content_index": 0,
                "part": part,
            },
        )
        item = {
            "id": item_id,
            "type": "message",
            "role": "assistant",
            "status": "completed",
            "content": [part],
        }
        self._emit(
            "response.output_item.done",
            {"output_index": output_index, "item": item},
        )
        self._completed_items[output_index] = item
        self._text_open = None

    def _open_tool_item(self, state: dict[str, Any]) -> None:
        self._close_text_item()
        output_index = self._next_output_index
        self._next_output_index += 1
        state["output_index"] = output_index
        state["added"] = True
        self._emit(
            "response.output_item.added",
            {
                "output_index": output_index,
                "item": {
                    "id": state["item_id"],
                    "type": "function_call",
                    "call_id": state["call_id"],
                    "name": state["name"],
                    "arguments": "",
                    "status": "in_progress",
                },
            },
        )
        pending = state["pending_parts"]
        if pending:
            buffered = "".join(pending)
            pending.clear()
            state["arg_parts"].append(buffered)
            self._emit(
                "response.function_call_arguments.delta",
                {
                    "item_id": state["item_id"],
                    "output_index": output_index,
                    "delta": buffered,
                },
            )

    def _process_tool_call_delta(self, tool_call: Mapping[str, Any]) -> None:
        raw_index = tool_call.get("index", 0)
        tc_index = raw_index if type(raw_index) is int else 0
        state = self._tool_states.get(tc_index)
        if state is None:
            raw_id = tool_call.get("id")
            call_id = (
                raw_id
                if isinstance(raw_id, str) and raw_id
                else f"call_{uuid.uuid4().hex[:24]}"
            )
            state = {
                "item_id": f"fc_{uuid.uuid4().hex[:24]}",
                "call_id": call_id,
                "name": "",
                "output_index": None,
                "added": False,
                "arg_parts": [],
                "pending_parts": [],
            }
            self._tool_states[tc_index] = state
        elif not state["added"]:
            raw_id = tool_call.get("id")
            if isinstance(raw_id, str) and raw_id:
                state["call_id"] = raw_id

        func = tool_call.get("function")
        func_map = func if isinstance(func, Mapping) else {}
        name = func_map.get("name")
        if isinstance(name, str) and name and not state["name"]:
            state["name"] = name
        if not state["added"] and state["name"]:
            self._open_tool_item(state)

        args_delta = func_map.get("arguments")
        if args_delta is None:
            return
        if isinstance(args_delta, str):
            arg_str = args_delta
        else:
            arg_str = json.dumps(args_delta, ensure_ascii=False)
        if not arg_str:
            return
        if state["added"]:
            state["arg_parts"].append(arg_str)
            self._emit(
                "response.function_call_arguments.delta",
                {
                    "item_id": state["item_id"],
                    "output_index": state["output_index"],
                    "delta": arg_str,
                },
            )
        else:
            state["pending_parts"].append(arg_str)

    def finish(self, responses_usage: dict[str, Any] | None) -> None:
        if self._finished:
            return
        self._finished = True
        self._close_text_item()
        added_states = [
            state
            for state in self._tool_states.values()
            if state["added"] and state["output_index"] is not None
        ]
        added_states.sort(key=lambda item: item["output_index"])
        for state in added_states:
            output_index = state["output_index"]
            arguments = "".join(state["arg_parts"])
            self._emit(
                "response.function_call_arguments.done",
                {
                    "item_id": state["item_id"],
                    "output_index": output_index,
                    "arguments": arguments,
                },
            )
            item = {
                "id": state["item_id"],
                "type": "function_call",
                "call_id": state["call_id"],
                "name": state["name"],
                "arguments": arguments,
                "status": "completed",
            }
            self._emit(
                "response.output_item.done",
                {"output_index": output_index, "item": item},
            )
            self._completed_items[output_index] = item
        output = [
            self._completed_items[index] for index in sorted(self._completed_items)
        ]
        response_obj = self._base_response("completed", output, usage=responses_usage)
        self._emit("response.completed", {"response": response_obj})

    def fail(self, message: str) -> None:
        if self._finished:
            return
        self._finished = True
        output = [
            self._completed_items[index] for index in sorted(self._completed_items)
        ]
        error = {"code": "server_error", "message": message}
        response_obj = self._base_response("failed", output, usage=None, error=error)
        self._emit("response.failed", {"response": response_obj})

    def emitted_tool_call_ids(self) -> list[str]:
        added_states = [
            state
            for state in self._tool_states.values()
            if state.get("added") and state.get("output_index") is not None
        ]
        added_states.sort(key=lambda item: item["output_index"])
        return [str(state["call_id"]) for state in added_states]


# ---------------------------------------------------------------------------
# JSONL logger, upstream opener, HTTP handler
# ---------------------------------------------------------------------------


class _JsonlRequestLogger:
    def __init__(self, log_path: Path) -> None:
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        # Ensure the log file exists even when only un-billed routes are used.
        with self.log_path.open("a", encoding="utf-8"):
            pass
        self._lock = threading.Lock()
        self._frozen = False
        self._persistence_errors: list[str] = []

    def _record_persistence_error(self, exc: OSError) -> None:
        self._persistence_errors.append(f"{type(exc).__name__}: {exc}")

    def append(self, row: Mapping[str, Any]) -> None:
        with self._lock:
            if self._frozen:
                raise RuntimeError("gateway_logger_frozen")
            line = json.dumps(dict(row), ensure_ascii=False, sort_keys=True) + "\n"
            try:
                with self.log_path.open("a", encoding="utf-8") as handle:
                    handle.write(line)
                    handle.flush()
                    os.fsync(handle.fileno())
            except OSError as exc:
                self._record_persistence_error(exc)
                raise

    def freeze(self) -> None:
        with self._lock:
            if self._frozen:
                return
            self._frozen = True
            try:
                with self.log_path.open("a", encoding="utf-8") as handle:
                    handle.flush()
                    os.fsync(handle.fileno())
            except OSError as exc:
                self._record_persistence_error(exc)
                raise

    @property
    def frozen(self) -> bool:
        with self._lock:
            return self._frozen

    def persistence_errors(self) -> tuple[str, ...]:
        with self._lock:
            return tuple(self._persistence_errors)


class _AllowedHostRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Re-validate every redirect target with the full upstream URL policy.

    Remote (non-loopback) upstreams must only redirect to allowlisted hosts
    over https with no URL userinfo credentials, and must never be redirected
    to a loopback target. Loopback upstreams (unit-test fake servers) may
    redirect to loopback http/https targets, but remote redirects must still
    satisfy the https + allowlist + no-userinfo rules.
    """

    def __init__(self, *, allow_loopback: bool = False) -> None:
        super().__init__()
        self._allow_loopback = bool(allow_loopback)

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[override]
        resolved_url = urljoin(req.full_url, newurl)
        parsed = urlsplit(resolved_url)
        scheme = parsed.scheme.casefold()
        hostname = (parsed.hostname or "").casefold()
        if scheme not in {"http", "https"}:
            raise urllib.error.URLError(
                f"blocked redirect to non-http(s) scheme {parsed.scheme!r}"
            )
        if hostname not in ALLOWED_UPSTREAM_HOSTS:
            raise urllib.error.URLError(
                f"blocked redirect to non-DeepSeek host {hostname!r}"
            )
        if parsed.username is not None or parsed.password is not None:
            raise urllib.error.URLError(
                "blocked redirect carrying URL userinfo credentials"
            )
        is_loopback = hostname in _LOOPBACK_HOSTS
        if not self._allow_loopback:
            if is_loopback:
                raise urllib.error.URLError(
                    "blocked redirect to loopback host "
                    f"{hostname!r} from remote upstream"
                )
            if scheme != "https":
                raise urllib.error.URLError(
                    f"blocked redirect to non-https remote URL {resolved_url!r}"
                )
        elif not is_loopback and scheme != "https":
            raise urllib.error.URLError(
                f"blocked redirect to non-https remote URL {resolved_url!r}"
            )
        return super().redirect_request(req, fp, code, msg, headers, resolved_url)


def _build_upstream_opener(
    *, allow_loopback: bool = False
) -> urllib.request.OpenerDirector:
    # An explicit empty ProxyHandler disables HTTP_PROXY/HTTPS_PROXY env vars
    # and Windows registry proxies so only direct upstream calls are possible.
    return urllib.request.build_opener(
        urllib.request.ProxyHandler({}),
        _AllowedHostRedirectHandler(allow_loopback=allow_loopback),
    )


def _build_terminal_row(
    *,
    attempt_id: str,
    host_protocol: str,
    configured_model_id: str,
    model_id: str | None,
    usage_role: str,
    upstream_url: str,
    started_at_utc: str,
    started_monotonic: float,
    status: str,
    http_status: int | None,
    resolved_model_id: str | None,
    input_includes_cache: bool,
    usage_fields: Mapping[str, Any],
    raw_usage: Mapping[str, Any] | None,
    error_message: str | None,
    translation_stats: Mapping[str, int] | None = None,
    evidence: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    latency_ms = round((time.monotonic() - started_monotonic) * 1000.0, 2)
    resolved_raw_usage = _sanitize_raw_usage(raw_usage)
    row = {
        "revision": 1,
        "lifecycle": "terminal",
        "status": status,
        "attempt_id": attempt_id,
        "host_protocol": host_protocol,
        "configured_model_id": configured_model_id,
        "model_id": model_id,
        "usage_role": usage_role,
        "upstream_url": upstream_url,
        "started_at_utc": started_at_utc,
        "finished_at_utc": _utc_now_iso(),
        "http_status": http_status,
        "latency_ms": latency_ms,
        "resolved_model_id": resolved_model_id,
        "billing_available": bool(usage_fields.get("billing_available", False)),
        "input_includes_cache": bool(input_includes_cache),
        "cache_miss_tokens": usage_fields.get("cache_miss_tokens"),
        "cache_read_tokens": usage_fields.get("cache_read_tokens"),
        "cache_write_tokens": usage_fields.get("cache_write_tokens"),
        "completion_tokens": usage_fields.get("completion_tokens"),
        "prompt_tokens": usage_fields.get("prompt_tokens"),
        "total_tokens": usage_fields.get("total_tokens"),
        "reasoning_tokens": usage_fields.get("reasoning_tokens"),
        "raw_usage": resolved_raw_usage,
        "error_message": error_message,
    }
    if evidence is None:
        evidence = _build_evidence_fields(
            status=status,
            request_reasoning=None,
            response_tracker=None,
        )
    row.update(evidence)
    if translation_stats is not None:
        stats_copy = {str(key): int(value) for key, value in translation_stats.items()}
        row["translation_stats"] = stats_copy
        if any(stats_copy.get(key, 0) > 0 for key in _TRANSLATION_ANOMALY_KEYS):
            row["translation_anomalies"] = stats_copy
    return row


def _error_payload(status: int, message: str, *, protocol: str) -> dict[str, Any]:
    if status == 403:
        error_type = "permission_error"
    elif 400 <= status < 500:
        error_type = "invalid_request_error"
    else:
        error_type = "server_error"
    if protocol == "anthropic":
        return {"type": "error", "error": {"type": error_type, "message": message}}
    return {"error": {"type": error_type, "message": message}}


def _parse_json_object(raw_body: bytes) -> dict[str, Any] | None:
    if not raw_body:
        return None
    try:
        parsed = json.loads(raw_body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None
    return parsed if isinstance(parsed, dict) else None


def _read_http_error_body(exc: urllib.error.HTTPError) -> tuple[bytes, str]:
    try:
        body = exc.read()
    except Exception:
        body = b""
    content_type = "application/json"
    try:
        if exc.headers is not None:
            content_type = exc.headers.get("Content-Type") or content_type
    except Exception:
        pass
    try:
        exc.close()
    except Exception:
        pass
    return body, content_type


def _transport_error_message(exc: BaseException) -> str:
    reason = getattr(exc, "reason", None)
    if reason is not None:
        return str(reason)
    return str(exc)


def _sanitize_error_token(value: Any) -> str | None:
    if not isinstance(value, str) or not value.strip():
        return None
    token = value.strip()
    if token in _ALLOWED_ERROR_TOKENS:
        return token
    if token.lower() in _ALLOWED_ERROR_TOKENS:
        return token.lower()
    return "unknown_error"


def _extract_payload_error_token(payload: Mapping[str, Any]) -> str | None:
    candidates: list[str | None] = []
    error_val = payload.get("error")
    if isinstance(error_val, Mapping):
        for key in ("type", "code"):
            candidates.append(_sanitize_error_token(error_val.get(key)))
    candidates.append(_sanitize_error_token(payload.get("code")))
    resolved = [token for token in candidates if token is not None]
    for token in resolved:
        if token != "unknown_error":
            return token
    if resolved:
        return resolved[0]
    return None


def _sanitize_logged_error_message(
    status_code: int | None,
    error_type: str | None,
    *,
    body: bytes | None = None,
    raw_message: str | None = None,
) -> str:
    """Build a closed-vocabulary, plaintext-free error summary for JSONL logs."""
    resolved_type = _sanitize_error_token(error_type)
    payload = b""
    text = ""
    if body is not None:
        payload = bytes(body)
        text = payload.decode("utf-8", errors="replace")
        if resolved_type is None:
            parsed = _parse_json_object(payload)
            if parsed is not None:
                resolved_type = _extract_payload_error_token(parsed)
    elif raw_message is not None:
        text = str(raw_message)
        payload = text.encode("utf-8")
        if resolved_type is None:
            try:
                parsed_raw = json.loads(text)
            except json.JSONDecodeError:
                parsed_raw = None
            if isinstance(parsed_raw, Mapping):
                resolved_type = _extract_payload_error_token(parsed_raw)
    if status_code is not None:
        prefix = f"upstream HTTP {status_code}"
    else:
        prefix = "upstream SSE error"
    if resolved_type is not None:
        prefix = f"{prefix} ({resolved_type})"
    if body is None and raw_message is None:
        return prefix
    digest = hashlib.sha256(payload).hexdigest()[:16]
    return f"{prefix} [len={len(text)}, sha256={digest}]"


def _http_error_message(status_code: int, body: bytes) -> str:
    return _sanitize_logged_error_message(status_code, None, body=body)


def _json_response_error_detected(
    resp_data: Mapping[str, Any] | None,
    *,
    host_protocol: str,
) -> bool:
    if not isinstance(resp_data, Mapping):
        return False
    error_val = resp_data.get("error")
    if isinstance(error_val, Mapping) or (
        error_val is not None and error_val is not False
    ):
        return True
    if host_protocol == "anthropic_messages" and resp_data.get("type") == "error":
        return True
    if (
        host_protocol == "openai_responses"
        and resp_data.get("status") in _RESPONSE_INCOMPLETE_STATUSES
    ):
        return True
    return False


def _is_valid_completed_anthropic_json(
    resp_data: Mapping[str, Any] | None,
) -> bool:
    if not isinstance(resp_data, Mapping) or not resp_data:
        return False
    if _json_response_error_detected(
        resp_data, host_protocol="anthropic_messages"
    ):
        return False
    if resp_data.get("type") == "message":
        return True
    content = resp_data.get("content")
    has_content = (isinstance(content, str) and bool(content)) or (
        isinstance(content, list) and bool(content)
    )
    if not has_content or resp_data.get("role") != "assistant":
        return False
    resp_id = resp_data.get("id")
    return isinstance(resp_id, str) and bool(resp_id.strip())


def _iter_anthropic_tool_result_ids(body: Mapping[str, Any]) -> list[str]:
    """Collect unique ``tool_result`` ``tool_use_id`` values in encounter order.

    Strictly read-only scan of Anthropic Messages ``messages[].content[]``
    blocks so the gateway can report tool-result visibility to the runner
    without mutating the forwarded request body.
    """
    messages = body.get("messages")
    if not isinstance(messages, list):
        return []
    ids: list[str] = []
    seen: set[str] = set()
    for message in messages:
        if not isinstance(message, Mapping):
            continue
        content = message.get("content")
        if not isinstance(content, list):
            continue
        for block in content:
            if not isinstance(block, Mapping):
                continue
            if block.get("type") != "tool_result":
                continue
            tool_use_id = block.get("tool_use_id")
            if not isinstance(tool_use_id, str) or not tool_use_id:
                continue
            if tool_use_id in seen:
                continue
            seen.add(tool_use_id)
            ids.append(tool_use_id)
    return ids


def _sniff_anthropic_json(
    body_bytes: bytes,
) -> tuple[str | None, dict[str, Any] | None]:
    try:
        data = json.loads(body_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None, None
    if not isinstance(data, Mapping):
        return None, None
    resolved_model: str | None = None
    model_val = data.get("model")
    if isinstance(model_val, str) and model_val.strip():
        resolved_model = model_val.strip()
    raw_usage: dict[str, Any] | None = None
    usage_val = data.get("usage")
    if isinstance(usage_val, Mapping) and usage_val:
        raw_usage = dict(usage_val)
    return resolved_model, raw_usage


def _sniff_chat_json(body_bytes: bytes) -> tuple[str | None, dict[str, Any] | None]:
    try:
        data = json.loads(body_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None, None
    if not isinstance(data, Mapping):
        return None, None
    resolved_model: str | None = None
    model_val = data.get("model")
    if isinstance(model_val, str) and model_val.strip():
        resolved_model = model_val.strip()
    raw_usage: dict[str, Any] | None = None
    usage_val = data.get("usage")
    if isinstance(usage_val, Mapping) and usage_val:
        raw_usage = dict(usage_val)
    return resolved_model, raw_usage


def _pump_passthrough_sse(
    resp: Any,
    client_write: Callable[[bytes], None],
    on_data: Callable[[str, str | None], None],
) -> str | None:
    """Forward raw SSE lines to the client while tee-parsing data blocks."""
    current_event: str | None = None
    data_lines: list[str] = []
    try:
        while True:
            raw_line = resp.readline()
            if not raw_line:
                break
            client_write(raw_line)
            line_text = raw_line.decode("utf-8", errors="replace").rstrip("\r\n")
            if line_text == "":
                if data_lines:
                    payload = "\n".join(data_lines)
                    data_lines.clear()
                    on_data(payload, current_event)
                current_event = None
                continue
            if line_text.startswith(":"):
                continue
            field, sep, value = line_text.partition(":")
            if not sep:
                continue
            if value.startswith(" "):
                value = value[1:]
            if field == "event":
                current_event = value.strip()
            elif field == "data":
                data_lines.append(value)
        if data_lines:
            payload = "\n".join(data_lines)
            data_lines.clear()
            on_data(payload, current_event)
    except Exception as exc:
        if data_lines:
            try:
                on_data("\n".join(data_lines), current_event)
            except Exception:
                pass
        return f"upstream stream read failed: {exc}"
    return None


def _iter_sse_events(
    readline: Callable[[], bytes],
) -> Any:
    """Yield ``(event_name, joined_data)`` pairs from an SSE byte stream."""
    current_event: str | None = None
    data_lines: list[str] = []
    while True:
        raw_line = readline()
        if not raw_line:
            if data_lines:
                payload = "\n".join(data_lines)
                data_lines.clear()
                event_name = current_event
                current_event = None
                yield event_name, payload
            return
        line_text = raw_line.decode("utf-8", errors="replace").rstrip("\r\n")
        if line_text == "":
            if data_lines:
                payload = "\n".join(data_lines)
                data_lines.clear()
                event_name = current_event
                current_event = None
                yield event_name, payload
            else:
                current_event = None
            continue
        if line_text.startswith(":"):
            continue
        field, sep, value = line_text.partition(":")
        if not sep:
            continue
        if value.startswith(" "):
            value = value[1:]
        if field == "event":
            current_event = value.strip()
        elif field == "data":
            data_lines.append(value)


class _GatewayHttpServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(
        self,
        server_address: tuple[str, int],
        RequestHandlerClass: type[BaseHTTPRequestHandler],
        bind_and_activate: bool = True,
    ) -> None:
        self._lifecycle_on_thread_start: Callable[[threading.Thread, Any], None] | None = None
        self._lifecycle_on_thread_finish: Callable[[threading.Thread, Any], None] | None = None
        super().__init__(
            server_address,
            RequestHandlerClass,
            bind_and_activate=bind_and_activate,
        )

    def process_request(self, request: Any, client_address: Any) -> None:
        # Register the accepted connection BEFORE the handler thread starts so
        # close() can never observe a drained server while an accepted socket
        # is not yet tracked.
        on_start = self._lifecycle_on_thread_start
        on_finish = self._lifecycle_on_thread_finish
        thread: threading.Thread | None = None
        try:
            thread = threading.Thread(
                target=self.process_request_thread,
                args=(request, client_address),
            )
            thread.daemon = self.daemon_threads
            if on_start is not None:
                on_start(thread, request)
            thread.start()
        except Exception:
            if thread is not None and on_finish is not None:
                on_finish(thread, request)
            raise

    def process_request_thread(self, request: Any, client_address: Any) -> None:
        try:
            super().process_request_thread(request, client_address)
        finally:
            on_finish = self._lifecycle_on_thread_finish
            if on_finish is not None:
                on_finish(threading.current_thread(), request)

    def handle_error(self, request: Any, client_address: Any) -> None:
        # Intentional cancellation closes tracked sockets out from under
        # handler threads; do not spam tracebacks for those benign OSErrors.
        exc = sys.exc_info()[1]
        if isinstance(exc, (OSError, ConnectionError)):
            return
        super().handle_error(request, client_address)


@dataclass
class DeepSeekGatewayHandle:
    """Running loopback DeepSeek gateway handle."""

    port: int
    log_path: Path
    upstream_base_url: str
    usage_role: str = "main_agent"
    _close_fn: Callable[..., None] | None = field(
        default=None, repr=False, compare=False
    )
    _translation_stats_fn: Callable[[], dict[str, int]] | None = field(
        default=None, repr=False, compare=False
    )

    def translation_stats(self) -> dict[str, int]:
        if self._translation_stats_fn is None:
            return {key: 0 for key in _TRANSLATION_STATS_KEYS}
        return self._translation_stats_fn()

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    @property
    def anthropic_base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}/anthropic"

    @property
    def openai_base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}/v1"

    def close(
        self,
        drain_timeout: float = 30.0,
        cancel_grace: float | None = None,
    ) -> None:
        if self._close_fn is not None:
            self._close_fn(drain_timeout, cancel_grace)

    def __enter__(self) -> "DeepSeekGatewayHandle":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


def start_deepseek_gateway(
    *,
    api_key: str,
    log_path: Path,
    upstream_base_url: str = "https://api.deepseek.com",
    usage_role: str = "main_agent",
    port: int = 0,
    on_anthropic_tool_result_observed: Callable[[str], None] | None = None,
    allowed_models: frozenset[str] | None = None,
    on_upstream_evidence: Callable[[dict[str, Any]], None] | None = None,
) -> DeepSeekGatewayHandle:
    """Start the shared loopback read-only DeepSeek gateway proxy."""
    if not isinstance(api_key, str) or not api_key.strip():
        raise ValueError("api_key must be a non-empty string")
    if not isinstance(usage_role, str) or not usage_role.strip():
        raise ValueError("usage_role must be a non-empty string")
    upstream_clean = _validate_upstream_base_url(upstream_base_url)
    resolved_allowed_models = (
        ALLOWED_DEEPSEEK_MODELS
        if allowed_models is None
        else frozenset(allowed_models)
    )
    initial_host = (urlsplit(upstream_clean).hostname or "").casefold()
    opener = _build_upstream_opener(
        allow_loopback=initial_host in _LOOPBACK_HOSTS
    )
    logger = _JsonlRequestLogger(Path(log_path))

    translation_lock = threading.Lock()
    translation_totals: dict[str, int] = {
        key: 0 for key in _TRANSLATION_STATS_KEYS
    }

    def _record_translation_stats(req_stats: Mapping[str, int]) -> None:
        with translation_lock:
            translation_totals["requests_translated"] += 1
            for key in _TRANSLATION_ANOMALY_KEYS:
                translation_totals[key] += int(req_stats.get(key, 0))
            for key in _TRANSLATION_MEDIA_STATS_KEYS:
                value = int(req_stats.get(key, 0))
                if value:
                    translation_totals[key] = (
                        int(translation_totals.get(key, 0)) + value
                    )

    def _snapshot_translation_stats() -> dict[str, int]:
        with translation_lock:
            return dict(translation_totals)

    lifecycle_lock = threading.Lock()
    lifecycle_cond = threading.Condition(lifecycle_lock)
    lifecycle: dict[str, Any] = {
        "state": "OPEN",
        "failure": None,
        "inflight": 0,
        "active_handler_threads": {},
        "busy_handler_threads": set(),
        "active_client_sockets": {},
        "active_upstream_responses": {},
        "active_attempts": {},
        "terminal_claimed_ids": set(),
        "terminal_committed_ids": set(),
        "terminalization_failed_ids": set(),
        "cancelled_attempt_ids": set(),
        "cancel_requested": False,
    }

    def _validate_timeout(name: str, value: Any) -> float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{name} must be a non-negative finite number")
        result = float(value)
        if not math.isfinite(result) or result < 0:
            raise ValueError(f"{name} must be a non-negative finite number")
        return result

    def _register_handler_thread(thread: threading.Thread, connection: Any) -> None:
        with lifecycle_cond:
            lifecycle["active_handler_threads"][thread] = connection
            lifecycle["active_client_sockets"][id(connection)] = connection
            lifecycle_cond.notify_all()

    def _unregister_handler_thread(thread: threading.Thread, connection: Any) -> None:
        with lifecycle_cond:
            lifecycle["active_handler_threads"].pop(thread, None)
            lifecycle["busy_handler_threads"].discard(thread)
            lifecycle["active_client_sockets"].pop(id(connection), None)
            lifecycle_cond.notify_all()

    def _register_upstream_response(resp: Any) -> None:
        with lifecycle_cond:
            lifecycle["active_upstream_responses"][id(resp)] = resp

    def _unregister_upstream_response(resp: Any) -> None:
        with lifecycle_cond:
            lifecycle["active_upstream_responses"].pop(id(resp), None)

    def _enter_inflight() -> bool:
        with lifecycle_cond:
            if lifecycle["state"] != "OPEN" or lifecycle["cancel_requested"]:
                return False
            lifecycle["inflight"] += 1
            lifecycle["busy_handler_threads"].add(threading.current_thread())
            return True

    def _exit_inflight() -> None:
        with lifecycle_cond:
            lifecycle["inflight"] = max(0, int(lifecycle["inflight"]) - 1)
            lifecycle["busy_handler_threads"].discard(threading.current_thread())
            lifecycle_cond.notify_all()

    def _register_attempt(attempt_id: str, metadata: dict[str, Any]) -> bool:
        with lifecycle_cond:
            if lifecycle["cancel_requested"]:
                return False
            if lifecycle["state"] not in {"OPEN", "CLOSING", "DRAINING"}:
                return False
            if (
                attempt_id in lifecycle["terminal_claimed_ids"]
                or attempt_id in lifecycle["terminal_committed_ids"]
            ):
                return False
            lifecycle["active_attempts"][attempt_id] = {
                **metadata,
                "pending_logged": False,
                "pending_failed": False,
                "cancelled": False,
            }
            lifecycle_cond.notify_all()
            return True

    def _claim_terminal(attempt_id: str) -> bool:
        with lifecycle_cond:
            if (
                attempt_id in lifecycle["terminal_claimed_ids"]
                or attempt_id in lifecycle["terminal_committed_ids"]
            ):
                return False
            lifecycle["terminal_claimed_ids"].add(attempt_id)
            lifecycle_cond.notify_all()
            return True

    def _mark_terminal_committed(attempt_id: str) -> None:
        with lifecycle_cond:
            lifecycle["terminal_committed_ids"].add(attempt_id)
            record = lifecycle["active_attempts"].get(attempt_id)
            if record is not None:
                record["terminal_committed"] = True
            lifecycle_cond.notify_all()

    def _mark_terminal_failed(attempt_id: str) -> None:
        with lifecycle_cond:
            lifecycle["terminalization_failed_ids"].add(attempt_id)
            record = lifecycle["active_attempts"].get(attempt_id)
            if record is not None:
                record["terminal_failed"] = True
            lifecycle_cond.notify_all()

    def _close_io_snapshot(sockets_list: list[Any], responses_list: list[Any]) -> None:
        seen_sockets: set[int] = set()
        for sock in sockets_list:
            sock_id = id(sock)
            if sock_id in seen_sockets:
                continue
            seen_sockets.add(sock_id)
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            try:
                sock.close()
            except OSError:
                pass
        seen_responses: set[int] = set()
        for resp in responses_list:
            resp_id = id(resp)
            if resp_id in seen_responses:
                continue
            seen_responses.add(resp_id)
            try:
                resp.close()
            except Exception:
                pass

    def _close_io_snapshot_bounded(
        sockets_list: list[Any],
        responses_list: list[Any],
        deadline: float,
    ) -> None:
        if not sockets_list and not responses_list:
            return
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return
        closer = threading.Thread(
            target=_close_io_snapshot,
            args=(list(sockets_list), list(responses_list)),
            daemon=True,
            name="rq4-deepseek-gateway-close-io",
        )
        closer.start()
        closer.join(timeout=max(0.0, deadline - time.monotonic()))

    def _terminalize_attempt_if_unclaimed(
        attempt_id: str,
        *,
        error_message: str = "gateway_cancelled_on_close",
        cancelled: bool = True,
        allow_inflight_pending: bool = False,
    ) -> bool:
        with lifecycle_cond:
            if (
                attempt_id in lifecycle["terminal_claimed_ids"]
                or attempt_id in lifecycle["terminal_committed_ids"]
            ):
                return False
            record = lifecycle["active_attempts"].get(attempt_id)
            if (
                record is None
                or (not allow_inflight_pending and not record.get("pending_logged"))
                or record.get("pending_failed")
            ):
                return False
            lifecycle["terminal_claimed_ids"].add(attempt_id)
            if cancelled:
                record["cancelled"] = True
                lifecycle["cancelled_attempt_ids"].add(attempt_id)
            snapshot = dict(record)
            lifecycle_cond.notify_all()
        try:
            row = _build_terminal_row(
                attempt_id=attempt_id,
                host_protocol=str(snapshot["host_protocol"]),
                configured_model_id=str(snapshot["configured_model_id"]),
                model_id=(
                    str(snapshot["model_id"])
                    if snapshot.get("model_id") is not None
                    else None
                ),
                usage_role=usage_role,
                upstream_url=str(snapshot["upstream_url"]),
                started_at_utc=str(snapshot["started_at_utc"]),
                started_monotonic=float(snapshot["started_monotonic"]),
                status="error",
                http_status=None,
                resolved_model_id=None,
                input_includes_cache=bool(
                    snapshot.get("input_includes_cache", False)
                ),
                usage_fields=_missing_usage_fields(),
                raw_usage=None,
                error_message=error_message,
                translation_stats=snapshot.get("translation_stats"),
                evidence=_build_evidence_fields(
                    status="error",
                    request_reasoning=snapshot.get("request_reasoning_evidence"),
                    response_tracker=None,
                    observed_tool_result_call_ids=snapshot.get(
                        "observed_tool_result_call_ids"
                    ),
                    synthesized_missing_tool_call_ids=snapshot.get(
                        "synthesized_missing_tool_call_ids"
                    ),
                ),
            )
            logger.append(row)
        except Exception:
            _mark_terminal_failed(attempt_id)
            return False
        _mark_terminal_committed(attempt_id)
        if on_upstream_evidence is not None:
            try:
                on_upstream_evidence(dict(row))
            except Exception:
                pass
        return True

    def _terminalize_cancelled_attempts() -> None:
        with lifecycle_cond:
            candidate_ids = sorted(
                attempt_id
                for attempt_id, record in lifecycle["active_attempts"].items()
                if attempt_id not in lifecycle["terminal_claimed_ids"]
                and attempt_id not in lifecycle["terminal_committed_ids"]
                and not record.get("pending_failed")
            )
        for attempt_id in candidate_ids:
            _terminalize_attempt_if_unclaimed(
                attempt_id,
                error_message="gateway_cancelled_on_close",
                cancelled=True,
                allow_inflight_pending=True,
            )

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        # --- send helpers -------------------------------------------------

        def _send_raw(self, status: int, body: bytes, content_type: str) -> None:
            self._response_started = True
            self.send_response(status)
            self.send_header("Content-Type", content_type or "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True
            if body:
                try:
                    self.wfile.write(body)
                except OSError:
                    pass

        def _send_json(self, status: int, payload: Mapping[str, Any]) -> None:
            body = json.dumps(dict(payload), ensure_ascii=False).encode("utf-8")
            self._send_raw(status, body, "application/json")

        def _send_error(self, status: int, message: str, *, protocol: str) -> None:
            self._send_json(status, _error_payload(status, message, protocol=protocol))

        def _send_closing_error(self, *, protocol: str) -> None:
            try:
                self._send_error(503, "gateway is closing", protocol=protocol)
            except OSError:
                pass

        @contextmanager
        def _use_response(self, resp: Any) -> Any:
            try:
                with resp:
                    yield resp
            finally:
                _unregister_upstream_response(resp)

        @contextmanager
        def _guard_attempt_terminal(self, attempt_id: str) -> Any:
            error_message = "gateway_attempt_exited_without_terminal"
            try:
                yield
            except BaseException as exc:
                error_message = (
                    "gateway_attempt_unhandled_exception: "
                    f"{type(exc).__name__}: {exc}"
                )
                raise
            finally:
                _terminalize_attempt_if_unclaimed(
                    attempt_id,
                    error_message=error_message,
                    cancelled=False,
                )

        def _send_sse_headers(self, status: int = 200) -> None:
            self._response_started = True
            self.send_response(status)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.send_header("X-Accel-Buffering", "no")
            self.end_headers()
            self.close_connection = True

        # --- logging helpers ---------------------------------------------

        def _log_pending(
            self,
            *,
            attempt_id: str,
            host_protocol: str,
            configured_model_id: str,
            model_id: str,
            upstream_url: str,
            started_at_utc: str,
            started_monotonic: float,
            input_includes_cache: bool,
            translation_stats: Mapping[str, int] | None = None,
            evidence_context: Mapping[str, Any] | None = None,
        ) -> bool:
            request_reasoning = (
                evidence_context.get("request_reasoning_evidence")
                if evidence_context is not None
                else None
            )
            metadata = {
                "attempt_id": attempt_id,
                "host_protocol": host_protocol,
                "configured_model_id": configured_model_id,
                "model_id": model_id,
                "upstream_url": upstream_url,
                "started_at_utc": started_at_utc,
                "started_monotonic": started_monotonic,
                "input_includes_cache": bool(input_includes_cache),
                "translation_stats": (
                    {str(key): int(value) for key, value in translation_stats.items()}
                    if translation_stats is not None
                    else None
                ),
                "request_reasoning_evidence": (
                    dict(request_reasoning)
                    if isinstance(request_reasoning, Mapping)
                    else None
                ),
                "observed_tool_result_call_ids": (
                    _dedupe_str_list(
                        evidence_context.get("observed_tool_result_call_ids")
                    )
                    if evidence_context is not None
                    else []
                ),
                "synthesized_missing_tool_call_ids": (
                    _ordered_str_list(
                        evidence_context.get(
                            "synthesized_missing_tool_call_ids"
                        )
                    )
                    if evidence_context is not None
                    else []
                ),
            }
            if not _register_attempt(attempt_id, metadata):
                return False
            try:
                logger.append(
                    {
                        "revision": 0,
                        "lifecycle": "pending",
                        "status": "pending",
                        "attempt_id": attempt_id,
                        "host_protocol": host_protocol,
                        "configured_model_id": configured_model_id,
                        "model_id": model_id,
                        "usage_role": usage_role,
                        "upstream_url": upstream_url,
                        "started_at_utc": started_at_utc,
                    }
                )
            except Exception:
                with lifecycle_cond:
                    record = lifecycle["active_attempts"].get(attempt_id)
                    if record is not None:
                        record["pending_failed"] = True
                    lifecycle_cond.notify_all()
                raise
            with lifecycle_cond:
                record = lifecycle["active_attempts"].get(attempt_id)
                if record is not None:
                    record["pending_logged"] = True
                cancelled = bool(lifecycle["cancel_requested"])
                lifecycle_cond.notify_all()
            if cancelled:
                # Close's cancellation sweep may have run before pending_logged
                # became visible; the worker itself must commit the terminal.
                _terminalize_attempt_if_unclaimed(
                    attempt_id,
                    error_message="gateway_cancelled_on_close",
                    cancelled=True,
                )
                return False
            return True

        def _log_terminal(
            self,
            *,
            attempt_id: str,
            host_protocol: str,
            configured_model_id: str,
            model_id: str | None,
            upstream_url: str,
            started_at_utc: str,
            started_monotonic: float,
            status: str,
            http_status: int | None,
            resolved_model_id: str | None,
            input_includes_cache: bool,
            usage_fields: Mapping[str, Any],
            raw_usage: Mapping[str, Any] | None,
            error_message: str | None,
            translation_stats: Mapping[str, int] | None = None,
            evidence: Mapping[str, Any] | None = None,
        ) -> None:
            if not _claim_terminal(attempt_id):
                return
            try:
                row = _build_terminal_row(
                    attempt_id=attempt_id,
                    host_protocol=host_protocol,
                    configured_model_id=configured_model_id,
                    model_id=model_id,
                    usage_role=usage_role,
                    upstream_url=upstream_url,
                    started_at_utc=started_at_utc,
                    started_monotonic=started_monotonic,
                    status=status,
                    http_status=http_status,
                    resolved_model_id=resolved_model_id,
                    input_includes_cache=input_includes_cache,
                    usage_fields=usage_fields,
                    raw_usage=raw_usage,
                    error_message=error_message,
                    translation_stats=translation_stats,
                    evidence=evidence,
                )
                logger.append(row)
            except Exception:
                _mark_terminal_failed(attempt_id)
                raise
            _mark_terminal_committed(attempt_id)
            if on_upstream_evidence is not None:
                try:
                    on_upstream_evidence(dict(row))
                except Exception:
                    pass

        def _log_blocked(
            self,
            *,
            host_protocol: str,
            configured_model_id: str,
            upstream_url: str,
            input_includes_cache: bool,
            reason: str,
            started_at_utc: str,
            started_monotonic: float,
            request_reasoning_evidence: Mapping[str, Any] | None = None,
            observed_tool_result_call_ids: Sequence[str] | None = None,
        ) -> None:
            self._log_terminal(
                attempt_id=_new_attempt_id(),
                host_protocol=host_protocol,
                configured_model_id=configured_model_id,
                model_id=None,
                upstream_url=upstream_url,
                started_at_utc=started_at_utc,
                started_monotonic=started_monotonic,
                status="blocked_provider",
                http_status=403,
                resolved_model_id=None,
                input_includes_cache=input_includes_cache,
                usage_fields=_missing_usage_fields(),
                raw_usage=None,
                error_message=reason,
                evidence=_build_evidence_fields(
                    status="blocked_provider",
                    request_reasoning=request_reasoning_evidence,
                    response_tracker=None,
                    observed_tool_result_call_ids=observed_tool_result_call_ids,
                ),
            )

        # --- request helpers ---------------------------------------------

        def _read_request_body(self) -> bytes | None:
            try:
                transfer_encoding = (
                    self.headers.get("Transfer-Encoding") or ""
                ).lower()
                if "chunked" in transfer_encoding:
                    chunks: list[bytes] = []
                    while True:
                        size_line = self.rfile.readline().strip()
                        if not size_line:
                            break
                        size = int(size_line.split(b";", 1)[0], 16)
                        if size == 0:
                            while True:
                                trailer = self.rfile.readline()
                                if trailer in (b"\r\n", b"\n", b""):
                                    break
                            break
                        chunks.append(self.rfile.read(size))
                        self.rfile.read(2)
                    return b"".join(chunks)
                length_header = self.headers.get("Content-Length")
                if length_header is None:
                    return b""
                length = int(length_header)
                if length < 0:
                    return None
                return self.rfile.read(length) if length > 0 else b""
            except (ValueError, OSError):
                return None

        def _validate_request_model(
            self,
            body: Mapping[str, Any],
            *,
            protocol: str,
            host_protocol: str,
            planned_upstream_url: str,
            input_includes_cache: bool,
            started_at_utc: str,
            started_monotonic: float,
        ) -> tuple[str, str] | None:
            model_raw = body.get("model")
            if not isinstance(model_raw, str) or not model_raw.strip():
                self._send_error(
                    400,
                    "request body must include a non-empty string 'model'",
                    protocol=protocol,
                )
                return None
            try:
                canonical = normalize_deepseek_model(
                    model_raw, allowed_models=resolved_allowed_models
                )
            except ProviderBlockedError as exc:
                self._log_blocked(
                    host_protocol=host_protocol,
                    configured_model_id=model_raw,
                    upstream_url=planned_upstream_url,
                    input_includes_cache=input_includes_cache,
                    reason=str(exc),
                    started_at_utc=started_at_utc,
                    started_monotonic=started_monotonic,
                    request_reasoning_evidence=_extract_request_reasoning_evidence(
                        body, host_protocol=host_protocol
                    ),
                    observed_tool_result_call_ids=(
                        _extract_observed_tool_result_call_ids(
                            body, host_protocol=host_protocol
                        )
                    ),
                )
                self._send_error(403, str(exc), protocol=protocol)
                return None
            return model_raw, canonical

        def _open_upstream(
            self,
            upstream_url: str,
            body_bytes: bytes,
            headers: Mapping[str, str],
        ) -> Any:
            req = urllib.request.Request(
                upstream_url,
                data=body_bytes,
                headers=dict(headers),
                method="POST",
            )
            resp = opener.open(req, timeout=_UPSTREAM_TIMEOUT_SECONDS)
            _register_upstream_response(resp)
            return resp

        # --- GET ----------------------------------------------------------

        def do_GET(self) -> None:  # noqa: N802
            current_thread = threading.current_thread()
            with lifecycle_cond:
                lifecycle["busy_handler_threads"].add(current_thread)
            try:
                self._response_started = False
                path = urlsplit(self.path).path
                if path == "/healthz":
                    with lifecycle_cond:
                        inflight_now = int(lifecycle["inflight"])
                    self._send_json(
                        200,
                        {
                            "status": "ok",
                            "upstream": upstream_clean,
                            "inflight": inflight_now,
                        },
                    )
                    return
                self._send_json(
                    404,
                    {
                        "error": {
                            "message": f"unsupported path: {path}",
                            "type": "invalid_request_error",
                        }
                    },
                )
            finally:
                with lifecycle_cond:
                    lifecycle["busy_handler_threads"].discard(current_thread)
                    lifecycle_cond.notify_all()

        # --- POST ---------------------------------------------------------

        def do_POST(self) -> None:  # noqa: N802
            self._response_started = False
            if not _enter_inflight():
                try:
                    self._send_json(
                        503,
                        {
                            "error": {
                                "message": "gateway is closing",
                                "type": "server_error",
                            }
                        },
                    )
                except OSError:
                    pass
                return
            try:
                self._handle_post()
            except Exception as exc:  # defensive: never drop client silently
                if not self._response_started:
                    try:
                        self._send_json(
                            500,
                            {
                                "error": {
                                    "message": f"gateway internal error: {exc}",
                                    "type": "server_error",
                                }
                            },
                        )
                    except OSError:
                        pass
                else:
                    traceback.print_exc()
            finally:
                _exit_inflight()

        def _handle_post(self) -> None:
            path = urlsplit(self.path).path
            if path in {"/anthropic/v1/messages", "/v1/messages"}:
                raw_body = self._read_request_body()
                if raw_body is None:
                    self._send_error(
                        400, "failed to read request body", protocol="anthropic"
                    )
                    return
                self._handle_anthropic_messages(raw_body)
                return
            if path in {
                "/anthropic/v1/messages/count_tokens",
                "/v1/messages/count_tokens",
            }:
                raw_body = self._read_request_body()
                if raw_body is None:
                    self._send_error(
                        400, "failed to read request body", protocol="anthropic"
                    )
                    return
                self._handle_anthropic_count_tokens(raw_body)
                return
            if path == "/v1/chat/completions":
                raw_body = self._read_request_body()
                if raw_body is None:
                    self._send_error(
                        400, "failed to read request body", protocol="openai"
                    )
                    return
                self._handle_openai_chat(raw_body)
                return
            if path == "/v1/responses":
                raw_body = self._read_request_body()
                if raw_body is None:
                    self._send_error(
                        400, "failed to read request body", protocol="openai"
                    )
                    return
                self._handle_openai_responses(raw_body)
                return
            self._send_json(
                404,
                {
                    "error": {
                        "message": f"unsupported path: {path}",
                        "type": "invalid_request_error",
                    }
                },
            )

        # --- Route A: Anthropic Messages ---------------------------------

        def _anthropic_headers(self, *, streaming: bool) -> dict[str, str]:
            client_version = self.headers.get("anthropic-version")
            anthropic_version = (
                client_version.strip()
                if isinstance(client_version, str) and client_version.strip()
                else "2023-06-01"
            )
            return {
                "Content-Type": "application/json",
                "x-api-key": api_key,
                "Authorization": f"Bearer {api_key}",
                "anthropic-version": anthropic_version,
                "Accept": "text/event-stream" if streaming else "application/json",
                "User-Agent": _USER_AGENT,
            }

        def _handle_anthropic_messages(self, raw_body: bytes) -> None:
            started_monotonic = time.monotonic()
            started_at_utc = _utc_now_iso()
            body = _parse_json_object(raw_body)
            if body is None:
                self._send_error(400, "invalid JSON request body", protocol="anthropic")
                return
            upstream_url = f"{upstream_clean}/anthropic/v1/messages"
            validated = self._validate_request_model(
                body,
                protocol="anthropic",
                host_protocol="anthropic_messages",
                planned_upstream_url=upstream_url,
                input_includes_cache=False,
                started_at_utc=started_at_utc,
                started_monotonic=started_monotonic,
            )
            if validated is None:
                return
            model_raw, canonical_model = validated
            tool_result_ids = (
                _iter_anthropic_tool_result_ids(body)
                if on_anthropic_tool_result_observed is not None
                else []
            )
            request_reasoning = _extract_request_reasoning_evidence(
                body, host_protocol="anthropic_messages"
            )
            observed_call_ids = _extract_observed_tool_result_call_ids(
                body, host_protocol="anthropic_messages"
            )
            synthesized_call_ids: list[str] = []
            response_tracker = _UpstreamResponseTracker()

            def evidence_for(status: str) -> dict[str, Any]:
                return _build_evidence_fields(
                    status=status,
                    request_reasoning=request_reasoning,
                    response_tracker=response_tracker,
                    observed_tool_result_call_ids=observed_call_ids,
                    synthesized_missing_tool_call_ids=synthesized_call_ids,
                )

            baseline_evidence = {
                "request_reasoning_evidence": request_reasoning,
                "observed_tool_result_call_ids": list(observed_call_ids),
                "synthesized_missing_tool_call_ids": list(synthesized_call_ids),
            }
            stream = body.get("stream") is True
            upstream_body = dict(body)
            upstream_body["model"] = canonical_model
            body_bytes = json.dumps(
                upstream_body, ensure_ascii=False, separators=(",", ":")
            ).encode("utf-8")
            attempt_id = _new_attempt_id()
            if not self._log_pending(
                attempt_id=attempt_id,
                host_protocol="anthropic_messages",
                configured_model_id=model_raw,
                model_id=canonical_model,
                upstream_url=upstream_url,
                started_at_utc=started_at_utc,
                started_monotonic=started_monotonic,
                input_includes_cache=False,
                evidence_context=baseline_evidence,
            ):
                self._send_closing_error(protocol="anthropic")
                return
            with self._guard_attempt_terminal(attempt_id):
                try:
                    resp = self._open_upstream(
                        upstream_url,
                        body_bytes,
                        self._anthropic_headers(streaming=stream),
                    )
                except urllib.error.HTTPError as exc:
                    error_body, error_ct = _read_http_error_body(exc)
                    status_code = int(exc.code)
                    self._log_terminal(
                        attempt_id=attempt_id,
                        host_protocol="anthropic_messages",
                        configured_model_id=model_raw,
                        model_id=canonical_model,
                        upstream_url=upstream_url,
                        started_at_utc=started_at_utc,
                        started_monotonic=started_monotonic,
                        status="error",
                        http_status=status_code,
                        resolved_model_id=None,
                        input_includes_cache=False,
                        usage_fields=_missing_usage_fields(),
                        raw_usage=None,
                        error_message=_http_error_message(status_code, error_body),
                        evidence=evidence_for("error"),
                    )
                    self._send_raw(status_code, error_body, error_ct)
                    return
                except (urllib.error.URLError, OSError) as exc:
                    message = _transport_error_message(exc)
                    self._log_terminal(
                        attempt_id=attempt_id,
                        host_protocol="anthropic_messages",
                        configured_model_id=model_raw,
                        model_id=canonical_model,
                        upstream_url=upstream_url,
                        started_at_utc=started_at_utc,
                        started_monotonic=started_monotonic,
                        status="error",
                        http_status=502,
                        resolved_model_id=None,
                        input_includes_cache=False,
                        usage_fields=_missing_usage_fields(),
                        raw_usage=None,
                        error_message=_sanitize_logged_error_message(
                            502, type(exc).__name__, raw_message=message
                        ),
                        evidence=evidence_for("error"),
                    )
                    self._send_error(
                        502, f"upstream request failed: {message}", protocol="anthropic"
                    )
                    return

                with self._use_response(resp):
                    upstream_status = int(getattr(resp, "status", 200))
                    upstream_ct = resp.headers.get("Content-Type") or ""
                    is_sse = "text/event-stream" in upstream_ct.lower()
                    if stream and is_sse:
                        self._stream_anthropic_passthrough(
                            resp,
                            attempt_id=attempt_id,
                            configured_model_id=model_raw,
                            canonical_model_id=canonical_model,
                            upstream_url=upstream_url,
                            started_at_utc=started_at_utc,
                            started_monotonic=started_monotonic,
                            upstream_status=upstream_status,
                            response_tracker=response_tracker,
                            evidence_for=evidence_for,
                            tool_result_ids=tool_result_ids,
                            on_anthropic_tool_result_observed=(
                                on_anthropic_tool_result_observed
                            ),
                        )
                        return
                    resp_body = resp.read()
                    resolved_model_id, raw_usage = _sniff_anthropic_json(resp_body)
                    resp_data = _parse_json_object(resp_body)
                    if resp_data is not None:
                        _record_anthropic_json_response(resp_data, response_tracker)
                    usage_fields = _extract_anthropic_usage(raw_usage)
                    if (
                        200 <= upstream_status < 300
                        and _is_valid_completed_anthropic_json(resp_data)
                    ):
                        status = "completed"
                        error_message = None
                    else:
                        status = "error"
                        error_message = _sanitize_logged_error_message(
                            upstream_status, None, body=resp_body
                        )
                    if (
                        status == "completed"
                        and on_anthropic_tool_result_observed is not None
                    ):
                        for tool_use_id in tool_result_ids:
                            try:
                                on_anthropic_tool_result_observed(tool_use_id)
                            except Exception:
                                pass
                    self._log_terminal(
                        attempt_id=attempt_id,
                        host_protocol="anthropic_messages",
                        configured_model_id=model_raw,
                        model_id=canonical_model,
                        upstream_url=upstream_url,
                        started_at_utc=started_at_utc,
                        started_monotonic=started_monotonic,
                        status=status,
                        http_status=upstream_status,
                        resolved_model_id=resolved_model_id,
                        input_includes_cache=False,
                        usage_fields=usage_fields,
                        raw_usage=raw_usage,
                        error_message=error_message,
                        evidence=evidence_for(status),
                    )
                    content_type = upstream_ct or (
                        "text/event-stream" if stream else "application/json"
                    )
                    self._send_raw(upstream_status, resp_body, content_type)

        def _stream_anthropic_passthrough(
            self,
            resp: Any,
            *,
            attempt_id: str,
            configured_model_id: str,
            canonical_model_id: str,
            upstream_url: str,
            started_at_utc: str,
            started_monotonic: float,
            upstream_status: int,
            response_tracker: _UpstreamResponseTracker,
            evidence_for: Callable[[str], dict[str, Any]],
            tool_result_ids: Sequence[str] = (),
            on_anthropic_tool_result_observed: Callable[[str], None] | None = None,
        ) -> None:
            self._send_sse_headers(upstream_status)
            client_closed = [False]

            def client_write(data: bytes) -> None:
                if client_closed[0]:
                    return
                try:
                    self.wfile.write(data)
                    self.wfile.flush()
                except OSError:
                    client_closed[0] = True

            parse_state: dict[str, Any] = {
                "resolved_model_id": None,
                "usage": {},
                "usage_seen": False,
                "sse_error": None,
                "sse_error_type": None,
                "sse_error_seen": False,
                "terminal_marker_seen": False,
            }

            def on_data(payload_text: str, event_name: str | None) -> None:
                payload_str = payload_text.strip()
                if (
                    isinstance(event_name, str)
                    and event_name.strip().lower() == "error"
                ):
                    parse_state["sse_error_seen"] = True
                    if parse_state["sse_error"] is None and payload_str:
                        parse_state["sse_error"] = payload_str
                if not payload_str:
                    return
                try:
                    payload = json.loads(payload_str)
                except json.JSONDecodeError:
                    return
                if not isinstance(payload, Mapping):
                    return
                event_type = payload.get("type")
                if not isinstance(event_type, str):
                    event_type = event_name
                _record_anthropic_sse_payload(payload, event_type, response_tracker)
                error_val = payload.get("error")
                has_error_payload = (
                    "error" in payload
                    and error_val is not None
                    and error_val is not False
                )
                if event_type == "error" or has_error_payload:
                    parse_state["sse_error_seen"] = True
                if event_type == "message_start":
                    message = payload.get("message")
                    if isinstance(message, Mapping):
                        model_val = message.get("model")
                        if isinstance(model_val, str) and model_val.strip():
                            parse_state["resolved_model_id"] = model_val.strip()
                        usage_val = message.get("usage")
                        if isinstance(usage_val, Mapping):
                            _merge_usage(parse_state["usage"], usage_val)
                            parse_state["usage_seen"] = True
                elif event_type == "message_delta":
                    usage_val = payload.get("usage")
                    if isinstance(usage_val, Mapping):
                        _merge_usage(parse_state["usage"], usage_val)
                        parse_state["usage_seen"] = True
                elif event_type == "message_stop":
                    parse_state["terminal_marker_seen"] = True
                elif event_type == "error" or has_error_payload:
                    if isinstance(error_val, Mapping):
                        parse_state["sse_error_type"] = _extract_payload_error_token(
                            payload
                        )
                        msg = error_val.get("message")
                        parse_state["sse_error"] = (
                            str(msg)
                            if msg is not None
                            else json.dumps(
                                dict(error_val),
                                ensure_ascii=False,
                                sort_keys=True,
                                default=str,
                            )
                        )
                    elif event_type == "error":
                        parse_state["sse_error_type"] = None
                        msg = payload.get("message")
                        parse_state["sse_error"] = (
                            str(msg)
                            if msg is not None
                            else json.dumps(
                                dict(payload),
                                ensure_ascii=False,
                                sort_keys=True,
                                default=str,
                            )
                        )
                    else:
                        parse_state["sse_error_type"] = None
                        parse_state["sse_error"] = str(error_val)

            stream_read_error = _pump_passthrough_sse(resp, client_write, on_data)
            raw_usage = (
                dict(parse_state["usage"])
                if parse_state["usage_seen"] and parse_state["usage"]
                else None
            )
            usage_fields = _extract_anthropic_usage(raw_usage)
            if parse_state["sse_error_seen"] or parse_state["sse_error"]:
                status = "error"
                error_message: str | None = _sanitize_logged_error_message(
                    None,
                    parse_state["sse_error_type"],
                    raw_message=str(parse_state["sse_error"] or ""),
                )
            elif stream_read_error:
                status = "error"
                error_message = _sanitize_logged_error_message(
                    None, "stream_read_error", raw_message=stream_read_error
                )
            elif not (200 <= upstream_status < 300):
                status = "error"
                error_message = f"upstream HTTP {upstream_status}"
            elif not parse_state["terminal_marker_seen"]:
                status = "error"
                error_message = "upstream SSE premature EOF"
            else:
                status = "completed"
                error_message = None
            if (
                status == "completed"
                and on_anthropic_tool_result_observed is not None
            ):
                for tool_use_id in tool_result_ids:
                    try:
                        on_anthropic_tool_result_observed(tool_use_id)
                    except Exception:
                        pass
            self._log_terminal(
                attempt_id=attempt_id,
                host_protocol="anthropic_messages",
                configured_model_id=configured_model_id,
                model_id=canonical_model_id,
                upstream_url=upstream_url,
                started_at_utc=started_at_utc,
                started_monotonic=started_monotonic,
                status=status,
                http_status=upstream_status,
                resolved_model_id=parse_state["resolved_model_id"],
                input_includes_cache=False,
                usage_fields=usage_fields,
                raw_usage=raw_usage,
                error_message=error_message,
                evidence=evidence_for(status),
            )

        def _handle_anthropic_count_tokens(self, raw_body: bytes) -> None:
            started_monotonic = time.monotonic()
            started_at_utc = _utc_now_iso()
            body = _parse_json_object(raw_body)
            if body is None:
                self._send_error(400, "invalid JSON request body", protocol="anthropic")
                return
            upstream_url = f"{upstream_clean}/anthropic/v1/messages/count_tokens"
            upstream_body = dict(body)
            model_raw = body.get("model")
            if isinstance(model_raw, str) and model_raw.strip():
                try:
                    canonical_model = normalize_deepseek_model(
                        model_raw, allowed_models=resolved_allowed_models
                    )
                except ProviderBlockedError as exc:
                    self._log_blocked(
                        host_protocol="anthropic_messages",
                        configured_model_id=model_raw,
                        upstream_url=upstream_url,
                        input_includes_cache=False,
                        reason=str(exc),
                        started_at_utc=started_at_utc,
                        started_monotonic=started_monotonic,
                        request_reasoning_evidence=_extract_request_reasoning_evidence(
                            body, host_protocol="anthropic_messages"
                        ),
                        observed_tool_result_call_ids=(
                            _extract_observed_tool_result_call_ids(
                                body, host_protocol="anthropic_messages"
                            )
                        ),
                    )
                    self._send_error(403, str(exc), protocol="anthropic")
                    return
                upstream_body["model"] = canonical_model
            body_bytes = json.dumps(
                upstream_body, ensure_ascii=False, separators=(",", ":")
            ).encode("utf-8")
            try:
                resp = self._open_upstream(
                    upstream_url,
                    body_bytes,
                    self._anthropic_headers(streaming=False),
                )
                with self._use_response(resp):
                    status_code = int(getattr(resp, "status", 200))
                    content_type = (
                        resp.headers.get("Content-Type") or "application/json"
                    )
                    resp_body = resp.read()
                self._send_raw(status_code, resp_body, content_type)
            except urllib.error.HTTPError as exc:
                error_body, error_ct = _read_http_error_body(exc)
                self._send_raw(int(exc.code), error_body, error_ct)
            except (urllib.error.URLError, OSError) as exc:
                message = _transport_error_message(exc)
                self._send_error(
                    502, f"upstream request failed: {message}", protocol="anthropic"
                )

        # --- Route B: OpenAI Chat Completions ----------------------------

        def _handle_openai_chat(self, raw_body: bytes) -> None:
            started_monotonic = time.monotonic()
            started_at_utc = _utc_now_iso()
            body = _parse_json_object(raw_body)
            if body is None:
                self._send_error(400, "invalid JSON request body", protocol="openai")
                return
            upstream_url = f"{upstream_clean}/v1/chat/completions"
            validated = self._validate_request_model(
                body,
                protocol="openai",
                host_protocol="openai_chat",
                planned_upstream_url=upstream_url,
                input_includes_cache=True,
                started_at_utc=started_at_utc,
                started_monotonic=started_monotonic,
            )
            if validated is None:
                return
            model_raw, canonical_model = validated
            request_reasoning = _extract_request_reasoning_evidence(
                body, host_protocol="openai_chat"
            )
            observed_call_ids = _extract_observed_tool_result_call_ids(
                body, host_protocol="openai_chat"
            )
            synthesized_call_ids: list[str] = []
            response_tracker = _UpstreamResponseTracker()

            def evidence_for(status: str) -> dict[str, Any]:
                return _build_evidence_fields(
                    status=status,
                    request_reasoning=request_reasoning,
                    response_tracker=response_tracker,
                    observed_tool_result_call_ids=observed_call_ids,
                    synthesized_missing_tool_call_ids=synthesized_call_ids,
                )

            baseline_evidence = {
                "request_reasoning_evidence": request_reasoning,
                "observed_tool_result_call_ids": list(observed_call_ids),
                "synthesized_missing_tool_call_ids": list(synthesized_call_ids),
            }
            stream = body.get("stream") is True
            upstream_body = dict(body)
            upstream_body["model"] = canonical_model
            if stream:
                existing_options = body.get("stream_options")
                stream_options = (
                    dict(existing_options)
                    if isinstance(existing_options, Mapping)
                    else {}
                )
                stream_options["include_usage"] = True
                upstream_body["stream_options"] = stream_options
            body_bytes = json.dumps(
                upstream_body, ensure_ascii=False, separators=(",", ":")
            ).encode("utf-8")
            attempt_id = _new_attempt_id()
            headers = {
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key}",
                "Accept": "text/event-stream" if stream else "application/json",
                "User-Agent": _USER_AGENT,
            }
            if not self._log_pending(
                attempt_id=attempt_id,
                host_protocol="openai_chat",
                configured_model_id=model_raw,
                model_id=canonical_model,
                upstream_url=upstream_url,
                started_at_utc=started_at_utc,
                started_monotonic=started_monotonic,
                input_includes_cache=True,
                evidence_context=baseline_evidence,
            ):
                self._send_closing_error(protocol="openai")
                return
            with self._guard_attempt_terminal(attempt_id):
                try:
                    resp = self._open_upstream(upstream_url, body_bytes, headers)
                except urllib.error.HTTPError as exc:
                    error_body, error_ct = _read_http_error_body(exc)
                    status_code = int(exc.code)
                    self._log_terminal(
                        attempt_id=attempt_id,
                        host_protocol="openai_chat",
                        configured_model_id=model_raw,
                        model_id=canonical_model,
                        upstream_url=upstream_url,
                        started_at_utc=started_at_utc,
                        started_monotonic=started_monotonic,
                        status="error",
                        http_status=status_code,
                        resolved_model_id=None,
                        input_includes_cache=True,
                        usage_fields=_missing_usage_fields(),
                        raw_usage=None,
                        error_message=_http_error_message(status_code, error_body),
                        evidence=evidence_for("error"),
                    )
                    self._send_raw(status_code, error_body, error_ct)
                    return
                except (urllib.error.URLError, OSError) as exc:
                    message = _transport_error_message(exc)
                    self._log_terminal(
                        attempt_id=attempt_id,
                        host_protocol="openai_chat",
                        configured_model_id=model_raw,
                        model_id=canonical_model,
                        upstream_url=upstream_url,
                        started_at_utc=started_at_utc,
                        started_monotonic=started_monotonic,
                        status="error",
                        http_status=502,
                        resolved_model_id=None,
                        input_includes_cache=True,
                        usage_fields=_missing_usage_fields(),
                        raw_usage=None,
                        error_message=_sanitize_logged_error_message(
                            502, type(exc).__name__, raw_message=message
                        ),
                        evidence=evidence_for("error"),
                    )
                    self._send_error(
                        502, f"upstream request failed: {message}", protocol="openai"
                    )
                    return

                with self._use_response(resp):
                    upstream_status = int(getattr(resp, "status", 200))
                    upstream_ct = resp.headers.get("Content-Type") or ""
                    is_sse = "text/event-stream" in upstream_ct.lower()
                    if stream and is_sse:
                        self._stream_openai_chat_passthrough(
                            resp,
                            attempt_id=attempt_id,
                            configured_model_id=model_raw,
                            canonical_model_id=canonical_model,
                            upstream_url=upstream_url,
                            started_at_utc=started_at_utc,
                            started_monotonic=started_monotonic,
                            upstream_status=upstream_status,
                            response_tracker=response_tracker,
                            evidence_for=evidence_for,
                        )
                        return
                    resp_body = resp.read()
                    resolved_model_id, raw_usage = _sniff_chat_json(resp_body)
                    resp_data = _parse_json_object(resp_body)
                    if resp_data is not None:
                        _record_chat_json_response(resp_data, response_tracker)
                    usage_fields = _extract_chat_usage(raw_usage)
                    if (
                        200 <= upstream_status < 300
                        and not _json_response_error_detected(
                            resp_data, host_protocol="openai_chat"
                        )
                    ):
                        status = "completed"
                        error_message = None
                    else:
                        status = "error"
                        error_message = _sanitize_logged_error_message(
                            upstream_status, None, body=resp_body
                        )
                    self._log_terminal(
                        attempt_id=attempt_id,
                        host_protocol="openai_chat",
                        configured_model_id=model_raw,
                        model_id=canonical_model,
                        upstream_url=upstream_url,
                        started_at_utc=started_at_utc,
                        started_monotonic=started_monotonic,
                        status=status,
                        http_status=upstream_status,
                        resolved_model_id=resolved_model_id,
                        input_includes_cache=True,
                        usage_fields=usage_fields,
                        raw_usage=raw_usage,
                        error_message=error_message,
                        evidence=evidence_for(status),
                    )
                    self._send_raw(
                        upstream_status,
                        resp_body,
                        upstream_ct or ("text/event-stream" if stream else "application/json"),
                    )

        def _stream_openai_chat_passthrough(
            self,
            resp: Any,
            *,
            attempt_id: str,
            configured_model_id: str,
            canonical_model_id: str,
            upstream_url: str,
            started_at_utc: str,
            started_monotonic: float,
            upstream_status: int,
            response_tracker: _UpstreamResponseTracker,
            evidence_for: Callable[[str], dict[str, Any]],
        ) -> None:
            self._send_sse_headers(upstream_status)
            client_closed = [False]

            def client_write(data: bytes) -> None:
                if client_closed[0]:
                    return
                try:
                    self.wfile.write(data)
                    self.wfile.flush()
                except OSError:
                    client_closed[0] = True

            parse_state: dict[str, Any] = {
                "resolved_model_id": None,
                "usage": None,
                "sse_error": None,
                "sse_error_type": None,
                "sse_error_seen": False,
                "terminal_marker_seen": False,
            }

            def on_data(payload_text: str, event_name: str | None) -> None:
                payload_str = payload_text.strip()
                if (
                    isinstance(event_name, str)
                    and event_name.strip().lower() == "error"
                ):
                    parse_state["sse_error_seen"] = True
                    if (
                        parse_state["sse_error"] is None
                        and payload_str
                        and payload_str != "[DONE]"
                    ):
                        parse_state["sse_error"] = payload_str
                if not payload_str:
                    return
                if payload_str == "[DONE]":
                    parse_state["terminal_marker_seen"] = True
                    return
                try:
                    payload = json.loads(payload_str)
                except json.JSONDecodeError:
                    return
                if not isinstance(payload, Mapping):
                    return
                _record_chat_sse_chunk(payload, response_tracker)
                model_val = payload.get("model")
                if isinstance(model_val, str) and model_val.strip():
                    parse_state["resolved_model_id"] = model_val.strip()
                usage_val = payload.get("usage")
                if isinstance(usage_val, Mapping) and usage_val:
                    parse_state["usage"] = dict(usage_val)
                error_val = payload.get("error")
                type_val = payload.get("type")
                has_error_field = (
                    "error" in payload
                    and error_val is not None
                    and error_val is not False
                )
                type_is_error = (
                    isinstance(type_val, str)
                    and type_val.strip().lower() == "error"
                )
                if has_error_field or type_is_error:
                    parse_state["sse_error_seen"] = True
                    if isinstance(error_val, Mapping):
                        parse_state["sse_error_type"] = _extract_payload_error_token(
                            payload
                        )
                        msg = error_val.get("message")
                        parse_state["sse_error"] = (
                            str(msg)
                            if msg is not None
                            else json.dumps(
                                dict(error_val),
                                ensure_ascii=False,
                                sort_keys=True,
                                default=str,
                            )
                        )
                    elif has_error_field:
                        parse_state["sse_error_type"] = None
                        parse_state["sse_error"] = str(error_val)
                    else:
                        parse_state["sse_error_type"] = _extract_payload_error_token(
                            payload
                        )
                        msg = payload.get("message")
                        parse_state["sse_error"] = (
                            str(msg)
                            if msg is not None
                            else json.dumps(
                                dict(payload),
                                ensure_ascii=False,
                                sort_keys=True,
                                default=str,
                            )
                        )
                else:
                    choices = payload.get("choices")
                    if isinstance(choices, list):
                        for choice in choices:
                            if (
                                isinstance(choice, Mapping)
                                and choice.get("finish_reason") is not None
                            ):
                                parse_state["terminal_marker_seen"] = True
                                break

            stream_read_error = _pump_passthrough_sse(resp, client_write, on_data)
            raw_usage = parse_state["usage"]
            usage_fields = _extract_chat_usage(raw_usage)
            if parse_state["sse_error_seen"] or parse_state["sse_error"]:
                status = "error"
                error_message: str | None = _sanitize_logged_error_message(
                    None,
                    parse_state["sse_error_type"],
                    raw_message=str(parse_state["sse_error"] or ""),
                )
            elif stream_read_error:
                status = "error"
                error_message = _sanitize_logged_error_message(
                    None, "stream_read_error", raw_message=stream_read_error
                )
            elif not (200 <= upstream_status < 300):
                status = "error"
                error_message = f"upstream HTTP {upstream_status}"
            elif not parse_state["terminal_marker_seen"]:
                status = "error"
                error_message = "upstream SSE premature EOF"
            else:
                status = "completed"
                error_message = None
            self._log_terminal(
                attempt_id=attempt_id,
                host_protocol="openai_chat",
                configured_model_id=configured_model_id,
                model_id=canonical_model_id,
                upstream_url=upstream_url,
                started_at_utc=started_at_utc,
                started_monotonic=started_monotonic,
                status=status,
                http_status=upstream_status,
                resolved_model_id=parse_state["resolved_model_id"],
                input_includes_cache=True,
                usage_fields=usage_fields,
                raw_usage=raw_usage,
                error_message=error_message,
                evidence=evidence_for(status),
            )

        # --- Route C: OpenAI Responses API -------------------------------

        def _handle_openai_responses(self, raw_body: bytes) -> None:
            started_monotonic = time.monotonic()
            started_at_utc = _utc_now_iso()
            body = _parse_json_object(raw_body)
            if body is None:
                self._send_error(400, "invalid JSON request body", protocol="openai")
                return
            upstream_url = f"{upstream_clean}/v1/chat/completions"
            validated = self._validate_request_model(
                body,
                protocol="openai",
                host_protocol="openai_responses",
                planned_upstream_url=upstream_url,
                input_includes_cache=True,
                started_at_utc=started_at_utc,
                started_monotonic=started_monotonic,
            )
            if validated is None:
                return
            model_raw, canonical_model = validated
            request_reasoning = _extract_request_reasoning_evidence(
                body, host_protocol="openai_responses"
            )
            observed_call_ids = _extract_observed_tool_result_call_ids(
                body, host_protocol="openai_responses"
            )
            req_stats: dict[str, int] = {
                key: 0 for key in _TRANSLATION_ANOMALY_KEYS
            }
            translation_meta: dict[str, Any] = {}
            try:
                chat_body = translate_responses_request_to_chat(
                    body,
                    allowed_models=resolved_allowed_models,
                    stats_out=req_stats,
                    translation_meta_out=translation_meta,
                )
            except ProviderBlockedError as exc:
                self._log_blocked(
                    host_protocol="openai_responses",
                    configured_model_id=model_raw,
                    upstream_url=upstream_url,
                    input_includes_cache=True,
                    reason=str(exc),
                    started_at_utc=started_at_utc,
                    started_monotonic=started_monotonic,
                    request_reasoning_evidence=request_reasoning,
                    observed_tool_result_call_ids=observed_call_ids,
                )
                self._send_error(403, str(exc), protocol="openai")
                return
            _record_translation_stats(req_stats)
            synthesized_call_ids = _ordered_str_list(
                translation_meta.get("synthesized_missing_tool_call_ids")
            )
            request_reasoning["request_reasoning_dropped_in_translation"] = int(
                translation_meta.get("dropped_reasoning_items", 0) or 0
            )
            response_tracker = _UpstreamResponseTracker()

            def evidence_for(status: str) -> dict[str, Any]:
                return _build_evidence_fields(
                    status=status,
                    request_reasoning=request_reasoning,
                    response_tracker=response_tracker,
                    observed_tool_result_call_ids=observed_call_ids,
                    synthesized_missing_tool_call_ids=synthesized_call_ids,
                )

            baseline_evidence = {
                "request_reasoning_evidence": request_reasoning,
                "observed_tool_result_call_ids": list(observed_call_ids),
                "synthesized_missing_tool_call_ids": list(synthesized_call_ids),
            }

            stream_requested = chat_body.get("stream") is True
            body_bytes = json.dumps(
                chat_body, ensure_ascii=False, separators=(",", ":")
            ).encode("utf-8")
            if len(body_bytes) > _MAX_UPSTREAM_REQUEST_BYTES:
                message = (
                    "translated request payload exceeds gateway limit: "
                    f"{len(body_bytes)} > {_MAX_UPSTREAM_REQUEST_BYTES} bytes"
                )
                attempt_id = _new_attempt_id()
                if not self._log_pending(
                    attempt_id=attempt_id,
                    host_protocol="openai_responses",
                    configured_model_id=model_raw,
                    model_id=canonical_model,
                    upstream_url=upstream_url,
                    started_at_utc=started_at_utc,
                    started_monotonic=started_monotonic,
                    input_includes_cache=True,
                    translation_stats=req_stats,
                    evidence_context=baseline_evidence,
                ):
                    self._send_closing_error(protocol="openai")
                    return
                self._log_terminal(
                    attempt_id=attempt_id,
                    host_protocol="openai_responses",
                    configured_model_id=model_raw,
                    model_id=canonical_model,
                    upstream_url=upstream_url,
                    started_at_utc=started_at_utc,
                    started_monotonic=started_monotonic,
                    status="error",
                    http_status=413,
                    resolved_model_id=None,
                    input_includes_cache=True,
                    usage_fields=_missing_usage_fields(),
                    raw_usage=None,
                    error_message=message,
                    translation_stats=req_stats,
                    evidence=evidence_for("error"),
                )
                self._send_error(413, message, protocol="openai")
                return
            attempt_id = _new_attempt_id()
            headers = {
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key}",
                "Accept": "text/event-stream" if stream_requested else "application/json",
                "User-Agent": _USER_AGENT,
            }
            if not self._log_pending(
                attempt_id=attempt_id,
                host_protocol="openai_responses",
                configured_model_id=model_raw,
                model_id=canonical_model,
                upstream_url=upstream_url,
                started_at_utc=started_at_utc,
                started_monotonic=started_monotonic,
                input_includes_cache=True,
                translation_stats=req_stats,
                evidence_context=baseline_evidence,
            ):
                self._send_closing_error(protocol="openai")
                return
            with self._guard_attempt_terminal(attempt_id):
                try:
                    resp = self._open_upstream(upstream_url, body_bytes, headers)
                except urllib.error.HTTPError as exc:
                    error_body, error_ct = _read_http_error_body(exc)
                    status_code = int(exc.code)
                    self._log_terminal(
                        attempt_id=attempt_id,
                        host_protocol="openai_responses",
                        configured_model_id=model_raw,
                        model_id=canonical_model,
                        upstream_url=upstream_url,
                        started_at_utc=started_at_utc,
                        started_monotonic=started_monotonic,
                        status="error",
                        http_status=status_code,
                        resolved_model_id=None,
                        input_includes_cache=True,
                        usage_fields=_missing_usage_fields(),
                        raw_usage=None,
                        error_message=_http_error_message(status_code, error_body),
                        translation_stats=req_stats,
                        evidence=evidence_for("error"),
                    )
                    self._send_raw(status_code, error_body, error_ct)
                    return
                except (urllib.error.URLError, OSError) as exc:
                    message = _transport_error_message(exc)
                    self._log_terminal(
                        attempt_id=attempt_id,
                        host_protocol="openai_responses",
                        configured_model_id=model_raw,
                        model_id=canonical_model,
                        upstream_url=upstream_url,
                        started_at_utc=started_at_utc,
                        started_monotonic=started_monotonic,
                        status="error",
                        http_status=502,
                        resolved_model_id=None,
                        input_includes_cache=True,
                        usage_fields=_missing_usage_fields(),
                        raw_usage=None,
                        error_message=_sanitize_logged_error_message(
                            502, type(exc).__name__, raw_message=message
                        ),
                        translation_stats=req_stats,
                        evidence=evidence_for("error"),
                    )
                    self._send_error(
                        502, f"upstream request failed: {message}", protocol="openai"
                    )
                    return

                instructions = body.get("instructions")
                instructions_out = (
                    instructions if isinstance(instructions, str) and instructions else None
                )
                max_out_raw = body.get("max_output_tokens")
                max_output_tokens_out = (
                    max_out_raw
                    if type(max_out_raw) is int and max_out_raw > 0
                    else None
                )
                temperature_raw = body.get("temperature")
                temperature_out = (
                    float(temperature_raw) if _is_number(temperature_raw) else None
                )
                top_p_raw = body.get("top_p")
                top_p_out = float(top_p_raw) if _is_number(top_p_raw) else None
                parallel_raw = body.get("parallel_tool_calls")
                parallel_tool_calls_out = (
                    parallel_raw if isinstance(parallel_raw, bool) else True
                )

                with self._use_response(resp):
                    upstream_status = int(getattr(resp, "status", 200))
                    upstream_ct = resp.headers.get("Content-Type") or ""
                    is_sse = "text/event-stream" in upstream_ct.lower()
                    if stream_requested and is_sse:
                        self._stream_responses_translation(
                            resp,
                            attempt_id=attempt_id,
                            configured_model_id=model_raw,
                            canonical_model_id=canonical_model,
                            upstream_url=upstream_url,
                            started_at_utc=started_at_utc,
                            started_monotonic=started_monotonic,
                            upstream_status=upstream_status,
                            instructions=instructions_out,
                            max_output_tokens=max_output_tokens_out,
                            temperature=temperature_out,
                            top_p=top_p_out,
                            parallel_tool_calls=parallel_tool_calls_out,
                            translation_stats=req_stats,
                            response_tracker=response_tracker,
                            evidence_for=evidence_for,
                        )
                        return
                    resp_body = resp.read()
                    if stream_requested:
                        message = (
                            "upstream returned non-SSE response for streaming "
                            "Responses request"
                        )
                        self._log_terminal(
                            attempt_id=attempt_id,
                            host_protocol="openai_responses",
                            configured_model_id=model_raw,
                            model_id=canonical_model,
                            upstream_url=upstream_url,
                            started_at_utc=started_at_utc,
                            started_monotonic=started_monotonic,
                            status="error",
                            http_status=502,
                            resolved_model_id=None,
                            input_includes_cache=True,
                            usage_fields=_missing_usage_fields(),
                            raw_usage=None,
                            error_message=message,
                            translation_stats=req_stats,
                            evidence=evidence_for("error"),
                        )
                        self._send_error(502, message, protocol="openai")
                        return
                    try:
                        chat_data = json.loads(resp_body.decode("utf-8"))
                    except (UnicodeDecodeError, json.JSONDecodeError):
                        chat_data = None
                    if not isinstance(chat_data, Mapping):
                        message = "upstream returned invalid JSON chat completion"
                        self._log_terminal(
                            attempt_id=attempt_id,
                            host_protocol="openai_responses",
                            configured_model_id=model_raw,
                            model_id=canonical_model,
                            upstream_url=upstream_url,
                            started_at_utc=started_at_utc,
                            started_monotonic=started_monotonic,
                            status="error",
                            http_status=502,
                            resolved_model_id=None,
                            input_includes_cache=True,
                            usage_fields=_missing_usage_fields(),
                            raw_usage=None,
                            error_message=message,
                            translation_stats=req_stats,
                            evidence=evidence_for("error"),
                        )
                        self._send_error(502, message, protocol="openai")
                        return
                    resolved_model_id: str | None = None
                    model_val = chat_data.get("model")
                    if isinstance(model_val, str) and model_val.strip():
                        resolved_model_id = model_val.strip()
                    raw_usage: dict[str, Any] | None = None
                    usage_val = chat_data.get("usage")
                    if isinstance(usage_val, Mapping) and usage_val:
                        raw_usage = dict(usage_val)
                    usage_fields = _extract_chat_usage(raw_usage)
                    responses_usage = _responses_usage_from_fields(usage_fields)
                    has_error = (
                        not (200 <= upstream_status < 300)
                        or _json_response_error_detected(
                            chat_data, host_protocol="openai_responses"
                        )
                    )
                    choices_val = chat_data.get("choices")
                    has_valid_completion = (
                        bool(chat_data)
                        and isinstance(choices_val, list)
                        and bool(choices_val)
                        and isinstance(choices_val[0], Mapping)
                    )
                    if has_error or not has_valid_completion:
                        status = "error"
                        client_status = (
                            upstream_status if upstream_status >= 400 else 502
                        )
                        error_message = _sanitize_logged_error_message(
                            upstream_status, None, body=resp_body
                        )
                        self._log_terminal(
                            attempt_id=attempt_id,
                            host_protocol="openai_responses",
                            configured_model_id=model_raw,
                            model_id=canonical_model,
                            upstream_url=upstream_url,
                            started_at_utc=started_at_utc,
                            started_monotonic=started_monotonic,
                            status=status,
                            http_status=client_status,
                            resolved_model_id=resolved_model_id,
                            input_includes_cache=True,
                            usage_fields=usage_fields,
                            raw_usage=raw_usage,
                            error_message=error_message,
                            translation_stats=req_stats,
                            evidence=evidence_for(status),
                        )
                        self._send_error(
                            client_status, error_message, protocol="openai"
                        )
                        return
                    response_obj = _chat_completion_to_response(
                        chat_data,
                        model=canonical_model,
                        instructions=instructions_out,
                        max_output_tokens=max_output_tokens_out,
                        temperature=temperature_out,
                        top_p=top_p_out,
                        parallel_tool_calls=parallel_tool_calls_out,
                        usage=responses_usage,
                    )
                    _record_chat_json_response(chat_data, response_tracker)
                    output_items = response_obj.get("output")
                    if isinstance(output_items, list):
                        for item in output_items:
                            if (
                                isinstance(item, Mapping)
                                and item.get("type") == "function_call"
                            ):
                                response_tracker.add_tool_call_id(
                                    item.get("call_id")
                                )
                    status = "completed"
                    error_message = None
                    self._log_terminal(
                        attempt_id=attempt_id,
                        host_protocol="openai_responses",
                        configured_model_id=model_raw,
                        model_id=canonical_model,
                        upstream_url=upstream_url,
                        started_at_utc=started_at_utc,
                        started_monotonic=started_monotonic,
                        status=status,
                        http_status=upstream_status,
                        resolved_model_id=resolved_model_id,
                        input_includes_cache=True,
                        usage_fields=usage_fields,
                        raw_usage=raw_usage,
                        error_message=error_message,
                        translation_stats=req_stats,
                        evidence=evidence_for(status),
                    )
                    self._send_json(200, response_obj)

        def _stream_responses_translation(
            self,
            resp: Any,
            *,
            attempt_id: str,
            configured_model_id: str,
            canonical_model_id: str,
            upstream_url: str,
            started_at_utc: str,
            started_monotonic: float,
            upstream_status: int,
            instructions: str | None,
            max_output_tokens: int | None,
            temperature: float | None,
            top_p: float | None,
            parallel_tool_calls: bool,
            translation_stats: Mapping[str, int] | None = None,
            response_tracker: _UpstreamResponseTracker | None = None,
            evidence_for: Callable[[str], dict[str, Any]] | None = None,
        ) -> None:
            self._send_sse_headers(upstream_status)
            client_closed = [False]

            def client_write(data: bytes) -> None:
                if client_closed[0]:
                    return
                try:
                    self.wfile.write(data)
                    self.wfile.flush()
                except OSError:
                    client_closed[0] = True

            sequence_box = [0]

            def emit_event(event_type: str, payload: Mapping[str, Any]) -> None:
                event_body: dict[str, Any] = {
                    "type": event_type,
                    "sequence_number": sequence_box[0],
                }
                event_body.update(payload)
                sequence_box[0] += 1
                encoded = (
                    f"event: {event_type}\n"
                    f"data: {json.dumps(event_body, ensure_ascii=False, separators=(',', ':'))}\n\n"
                ).encode("utf-8")
                client_write(encoded)

            translator = _ResponsesEventTranslator(
                emit_event,
                model=canonical_model_id,
                instructions=instructions,
                max_output_tokens=max_output_tokens,
                temperature=temperature,
                top_p=top_p,
                parallel_tool_calls=parallel_tool_calls,
            )
            translator.emit_created()

            resolved_model_id: str | None = None
            raw_usage: dict[str, Any] | None = None
            stream_error_message: str | None = None
            stream_error_type: str | None = None
            stream_error_seen = False
            terminal_marker_seen = False
            try:
                for _event_name, payload_text in _iter_sse_events(resp.readline):
                    event_name = (
                        _event_name.strip().lower()
                        if isinstance(_event_name, str)
                        else None
                    )
                    text = payload_text.strip()
                    if event_name == "error":
                        stream_error_seen = True
                        if stream_error_message is None and text:
                            stream_error_message = text
                        break
                    if not text:
                        continue
                    if text == "[DONE]":
                        terminal_marker_seen = True
                        break
                    try:
                        chunk = json.loads(text)
                    except json.JSONDecodeError:
                        continue
                    if not isinstance(chunk, Mapping):
                        continue
                    if response_tracker is not None:
                        _record_chat_sse_chunk(chunk, response_tracker)
                    model_val = chunk.get("model")
                    if isinstance(model_val, str) and model_val.strip():
                        resolved_model_id = model_val.strip()
                    usage_val = chunk.get("usage")
                    if isinstance(usage_val, Mapping) and usage_val:
                        raw_usage = dict(usage_val)
                    error_val = chunk.get("error")
                    chunk_type = chunk.get("type")
                    has_error_field = (
                        "error" in chunk
                        and error_val is not None
                        and error_val is not False
                    )
                    type_is_error = (
                        isinstance(chunk_type, str)
                        and chunk_type.strip().lower() == "error"
                    )
                    if type_is_error or has_error_field:
                        stream_error_seen = True
                        if isinstance(error_val, Mapping):
                            if stream_error_type is None:
                                stream_error_type = _extract_payload_error_token(
                                    chunk
                                )
                            if stream_error_message is None:
                                msg = error_val.get("message")
                                stream_error_message = (
                                    str(msg)
                                    if msg is not None
                                    else json.dumps(
                                        dict(error_val),
                                        ensure_ascii=False,
                                        sort_keys=True,
                                        default=str,
                                    )
                                )
                        elif has_error_field:
                            if stream_error_message is None:
                                stream_error_message = str(error_val)
                        else:
                            if stream_error_type is None:
                                stream_error_type = _extract_payload_error_token(
                                    chunk
                                )
                            if stream_error_message is None:
                                msg = chunk.get("message")
                                stream_error_message = (
                                    str(msg)
                                    if msg is not None
                                    else json.dumps(
                                        dict(chunk),
                                        ensure_ascii=False,
                                        sort_keys=True,
                                        default=str,
                                    )
                                )
                        continue
                    choices = chunk.get("choices")
                    if isinstance(choices, list):
                        for choice in choices:
                            if (
                                isinstance(choice, Mapping)
                                and choice.get("finish_reason") is not None
                            ):
                                terminal_marker_seen = True
                                break
                    translator.process_chat_chunk(chunk)
            except Exception as exc:
                stream_error_message = f"upstream stream read failed: {exc}"
                stream_error_type = type(exc).__name__

            usage_fields = _extract_chat_usage(raw_usage)
            responses_usage = _responses_usage_from_fields(usage_fields)
            if stream_error_seen or stream_error_message:
                status = "error"
                error_message: str | None = _sanitize_logged_error_message(
                    None,
                    stream_error_type,
                    raw_message=str(stream_error_message or ""),
                )
            elif not (200 <= upstream_status < 300):
                status = "error"
                error_message = f"upstream HTTP {upstream_status}"
            elif not terminal_marker_seen:
                status = "error"
                error_message = "upstream SSE premature EOF"
            else:
                status = "completed"
                error_message = None
            if status == "completed":
                translator.finish(responses_usage)
            else:
                translator.fail(error_message or "upstream stream failed")
            if response_tracker is not None:
                response_tracker.set_tool_call_ids(
                    translator.emitted_tool_call_ids()
                )
            self._log_terminal(
                attempt_id=attempt_id,
                host_protocol="openai_responses",
                configured_model_id=configured_model_id,
                model_id=canonical_model_id,
                upstream_url=upstream_url,
                started_at_utc=started_at_utc,
                started_monotonic=started_monotonic,
                status=status,
                http_status=upstream_status,
                resolved_model_id=resolved_model_id,
                input_includes_cache=True,
                usage_fields=usage_fields,
                raw_usage=raw_usage,
                error_message=error_message,
                translation_stats=translation_stats,
                evidence=evidence_for(status) if evidence_for is not None else None,
            )

    server = _GatewayHttpServer(("127.0.0.1", port), Handler)
    server._lifecycle_on_thread_start = _register_handler_thread
    server._lifecycle_on_thread_finish = _unregister_handler_thread
    actual_port = int(server.server_address[1])
    thread = threading.Thread(
        target=server.serve_forever,
        kwargs={"poll_interval": 0.05},
        daemon=True,
        name=f"rq4-deepseek-gateway-{actual_port}",
    )
    thread.start()

    def _close(
        drain_timeout: float = 30.0,
        cancel_grace: float | None = None,
    ) -> None:
        # drain_timeout/cancel_grace may be passed positionally or by keyword.
        drain_timeout = _validate_timeout("drain_timeout", drain_timeout)
        if cancel_grace is None:
            effective_cancel_grace = min(5.0, max(0.2, drain_timeout))
        else:
            effective_cancel_grace = _validate_timeout("cancel_grace", cancel_grace)
        with lifecycle_cond:
            while True:
                state_name = lifecycle["state"]
                if state_name == "CLOSED":
                    return
                if state_name == "FAILED":
                    failure = lifecycle["failure"]
                    if isinstance(failure, GatewayDrainError):
                        raise failure
                    raise GatewayDrainError("gateway_close_failed")
                if state_name == "OPEN":
                    lifecycle["state"] = "CLOSING"
                    lifecycle_cond.notify_all()
                    break
                lifecycle_cond.wait()
        try:
            server.shutdown()
            server.server_close()
            thread.join(timeout=5.0)
            with lifecycle_cond:
                if lifecycle["state"] == "CLOSING":
                    lifecycle["state"] = "DRAINING"
                    lifecycle_cond.notify_all()
            drain_deadline = time.monotonic() + drain_timeout
            while True:
                idle_sockets: list[Any] = []
                with lifecycle_cond:
                    if (
                        int(lifecycle["inflight"]) <= 0
                        and not lifecycle["active_handler_threads"]
                    ):
                        break
                    for th, conn in list(lifecycle["active_handler_threads"].items()):
                        if th not in lifecycle["busy_handler_threads"]:
                            idle_sockets.append(conn)
                    if not idle_sockets:
                        remaining = drain_deadline - time.monotonic()
                        if remaining <= 0:
                            break
                        lifecycle_cond.wait(timeout=remaining)
                if idle_sockets:
                    _close_io_snapshot(idle_sockets, [])
                    with lifecycle_cond:
                        remaining = drain_deadline - time.monotonic()
                        if remaining <= 0:
                            break
                        if (
                            int(lifecycle["inflight"]) <= 0
                            and not lifecycle["active_handler_threads"]
                        ):
                            break
                        lifecycle_cond.wait(timeout=min(remaining, 0.05))
            with lifecycle_cond:
                drained_naturally = (
                    int(lifecycle["inflight"]) <= 0
                    and not lifecycle["active_handler_threads"]
                )
            if not drained_naturally:
                with lifecycle_cond:
                    if lifecycle["state"] == "DRAINING":
                        lifecycle["state"] = "CANCELLING"
                    lifecycle["cancel_requested"] = True
                    sockets_list = list(lifecycle["active_client_sockets"].values())
                    responses_list = list(
                        lifecycle["active_upstream_responses"].values()
                    )
                    lifecycle_cond.notify_all()
                cancel_deadline = time.monotonic() + effective_cancel_grace
                _close_io_snapshot_bounded(
                    sockets_list, responses_list, cancel_deadline
                )
                while True:
                    with lifecycle_cond:
                        if (
                            int(lifecycle["inflight"]) <= 0
                            and not lifecycle["active_handler_threads"]
                        ):
                            break
                        remaining = cancel_deadline - time.monotonic()
                        if remaining <= 0:
                            break
                        sockets_list = list(
                            lifecycle["active_client_sockets"].values()
                        )
                        responses_list = list(
                            lifecycle["active_upstream_responses"].values()
                        )
                        lifecycle_cond.wait(timeout=min(remaining, 0.05))
                    _close_io_snapshot_bounded(
                        sockets_list, responses_list, cancel_deadline
                    )
            # Final sweep: no pending attempt may survive without a committed
            # terminal before the gateway declares itself CLOSED.
            _terminalize_cancelled_attempts()
            with lifecycle_cond:
                alive_count = len(lifecycle["active_handler_threads"])
                inflight_remaining = int(lifecycle["inflight"])
                pending_ids = sorted(
                    attempt_id
                    for attempt_id in lifecycle["active_attempts"]
                    if attempt_id not in lifecycle["terminal_committed_ids"]
                )
                terminalization_failed = sorted(
                    lifecycle["terminalization_failed_ids"]
                )
                cancelled_ids = sorted(lifecycle["cancelled_attempt_ids"])
                remaining_inflight = max(inflight_remaining, alive_count)
            persistence_errors = logger.persistence_errors()
            if (
                alive_count
                or inflight_remaining > 0
                or pending_ids
                or terminalization_failed
                or persistence_errors
            ):
                error = GatewayDrainError(
                    (
                        "gateway_drain_failed:"
                        f" remaining_inflight={remaining_inflight},"
                        f" pending_attempts={len(pending_ids)},"
                        f" terminalization_failed={len(terminalization_failed)},"
                        f" persistence_errors={len(persistence_errors)}"
                    ),
                    remaining_inflight=remaining_inflight,
                    pending_attempt_ids=tuple(pending_ids),
                    terminalization_failed=tuple(terminalization_failed),
                    cancelled_attempt_ids=tuple(cancelled_ids),
                )
                with lifecycle_cond:
                    lifecycle["failure"] = error
                    lifecycle["state"] = "FAILED"
                    lifecycle_cond.notify_all()
                raise error
            try:
                logger.freeze()
            except Exception as freeze_exc:
                error = GatewayDrainError(
                    (
                        "gateway_ledger_freeze_failed:"
                        f" remaining_inflight={remaining_inflight},"
                        f" pending_attempts={len(pending_ids)},"
                        f" persistence_errors={len(logger.persistence_errors())}"
                    ),
                    remaining_inflight=remaining_inflight,
                    pending_attempt_ids=tuple(pending_ids),
                    terminalization_failed=tuple(terminalization_failed),
                    cancelled_attempt_ids=tuple(cancelled_ids),
                )
                with lifecycle_cond:
                    lifecycle["failure"] = error
                    lifecycle["state"] = "FAILED"
                    lifecycle_cond.notify_all()
                raise error from freeze_exc
            with lifecycle_cond:
                lifecycle["state"] = "CLOSED"
                lifecycle_cond.notify_all()
        except GatewayDrainError:
            raise
        except Exception as exc:
            with lifecycle_cond:
                alive_count = len(lifecycle["active_handler_threads"])
                inflight_remaining = int(lifecycle["inflight"])
                pending_ids = sorted(
                    attempt_id
                    for attempt_id in lifecycle["active_attempts"]
                    if attempt_id not in lifecycle["terminal_committed_ids"]
                )
                terminalization_failed = sorted(
                    lifecycle["terminalization_failed_ids"]
                )
                cancelled_ids = sorted(lifecycle["cancelled_attempt_ids"])
                error = GatewayDrainError(
                    f"gateway_close_failed: {type(exc).__name__}",
                    remaining_inflight=max(inflight_remaining, alive_count),
                    pending_attempt_ids=tuple(pending_ids),
                    terminalization_failed=tuple(terminalization_failed),
                    cancelled_attempt_ids=tuple(cancelled_ids),
                )
                lifecycle["failure"] = error
                lifecycle["state"] = "FAILED"
                lifecycle_cond.notify_all()
            raise error from exc

    return DeepSeekGatewayHandle(
        port=actual_port,
        log_path=Path(log_path),
        upstream_base_url=upstream_clean,
        usage_role=usage_role,
        _close_fn=_close,
        _translation_stats_fn=_snapshot_translation_stats,
    )


__all__ = [
    "ALLOWED_DEEPSEEK_MODELS",
    "ALLOWED_UPSTREAM_HOSTS",
    "DeepSeekGatewayHandle",
    "GatewayDrainError",
    "ProviderBlockedError",
    "normalize_deepseek_model",
    "start_deepseek_gateway",
    "translate_responses_request_to_chat",
]
