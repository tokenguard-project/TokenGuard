"""Local OpenAI-compatible transparent telemetry proxy with hard zero-Claude circuit-breaker.

Used by the 4 external native open-source harnesses (TRAE Agent, SWE-agent,
mini-swe-agent, Smolagents) and their auxiliary models (CoACT 4B compressor,
SupervisorAgent monitor, Graphectory plan_monitor) to guarantee:
1. Hard zero-Claude enforcement: any request naming a Claude/Anthropic model or
   targeting an Anthropic upstream host is immediately blocked with HTTP 403.
2. 1:1 physical request accounting into ``physical_requests.jsonl`` preserving
   DeepSeek ``prompt_cache_hit_tokens`` / ``prompt_cache_miss_tokens`` and
   explicitly marking missing usage as ``billing_available=False`` (never 0-filled).
3. Clean role separation between host task bucket ``M`` (``main_agent``) and
   external tool/baseline auxiliary bucket ``X`` (``baseline_coact``,
   ``baseline_supervisor``, ``baseline_graphectory``, ``baseline_mwl``).
"""

from __future__ import annotations

import http.server
import json
import os
import socketserver
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Final

DEFAULT_PRICING_PATH: Final[Path] = Path(
    r"E:\rq4-experiments\registry\pricing\pricing_v1.json"
)
VALID_USAGE_ROLES: Final[frozenset[str]] = frozenset(
    {
        "main_agent",
        "subagent",
        "title",
        "compaction",
        "baseline_coact",
        "baseline_supervisor",
        "baseline_graphectory",
        "baseline_mwl",
    }
)
_BLOCKED_MODEL_TOKENS: Final[tuple[str, ...]] = ("claude", "anthropic")
_BLOCKED_HOST_TOKENS: Final[tuple[str, ...]] = ("anthropic.com", "api.anthropic")


class ClaudeModelBlockedError(RuntimeError):
    """Raised when a Stage 1 request attempts to call a Claude/Anthropic model or host."""


def assert_non_claude_target(model_id: str | None, upstream_url: str | None = None) -> None:
    """Enforce the Stage 1 zero-Claude iron rule on both model IDs and upstream URLs."""
    model_low = (model_id or "").strip().casefold()
    if model_low and not model_low.startswith("rq4-local-mock"):
        for tok in _BLOCKED_MODEL_TOKENS:
            if tok in model_low:
                raise ClaudeModelBlockedError(
                    f"Stage 1 zero-Claude circuit-breaker blocked model={model_id!r}"
                )
    if upstream_url:
        parsed = urllib.parse.urlparse(upstream_url)
        host = (parsed.hostname or "").casefold()
        for tok in _BLOCKED_HOST_TOKENS:
            if tok in host:
                raise ClaudeModelBlockedError(
                    f"Stage 1 zero-Claude circuit-breaker blocked upstream host={host!r}"
                )


def load_pricing_table(pricing_path: Path = DEFAULT_PRICING_PATH) -> dict[str, Any]:
    """Load frozen pricing_v1.json and verify CoACT 4B pricing is strictly non-zero."""
    data = json.loads(pricing_path.read_text(encoding="utf-8"))
    models = data.get("models", {})
    coact = models.get("Kndy666/CoACT")
    if not isinstance(coact, Mapping):
        raise ValueError("pricing table missing Kndy666/CoACT entry")
    if float(coact.get("input_per_1m", 0.0)) <= 0.0 or float(coact.get("output_per_1m", 0.0)) <= 0.0:
        raise ValueError("Kndy666/CoACT 4B pricing must be strictly non-zero USD/1M")
    return data


def compute_request_cost_usd(
    record: Mapping[str, Any], pricing_data: Mapping[str, Any]
) -> float | None:
    """Compute exact USD cost for one physical_requests.jsonl row using frozen pricing."""
    if record.get("billing_available") is not True:
        return None
    model_id = str(record.get("model_id") or record.get("model") or "")
    models = pricing_data.get("models", {})
    price = models.get(model_id)
    if not isinstance(price, Mapping):
        return None
    uncached = int(record["cache_miss_tokens"])
    cache_read = int(record["cache_read_tokens"])
    cache_write = int(record.get("cache_write_tokens") or 0)
    output = int(record["completion_tokens"])
    return (
        uncached * float(price["input_per_1m"])
        + cache_read * float(price["cache_read_per_1m"])
        + cache_write * float(price.get("cache_write_per_1m", 0.0))
        + output * float(price["output_per_1m"])
    ) / 1_000_000.0


def parse_openai_usage(
    payload: Mapping[str, Any],
) -> tuple[bool, int | None, int | None, int | None, int | None, int | None]:
    """Extract mutually exclusive 4-column token counts from OpenAI/DeepSeek JSON response.

    Returns ``(billing_available, prompt_tokens, cache_read, cache_miss, cache_write, completion)``.
    Never silently zero-fills missing prompt/completion usage.
    """
    usage = payload.get("usage")
    if not isinstance(usage, Mapping):
        return False, None, None, None, None, None
    prompt_tok = usage.get("prompt_tokens")
    if prompt_tok is None:
        prompt_tok = usage.get("input_tokens")
    comp_tok = usage.get("completion_tokens")
    if comp_tok is None:
        comp_tok = usage.get("output_tokens")
    if type(prompt_tok) is not int or type(comp_tok) is not int or prompt_tok < 0 or comp_tok < 0:
        return False, None, None, None, None, None

    cache_read = usage.get("prompt_cache_hit_tokens")
    cache_miss = usage.get("prompt_cache_miss_tokens")
    if cache_read is None:
        details = usage.get("prompt_tokens_details")
        if isinstance(details, Mapping) and type(details.get("cached_tokens")) is int:
            cache_read = details["cached_tokens"]
    if cache_read is None:
        cache_read = 0
    if type(cache_read) is not int or cache_read < 0:
        return False, None, None, None, None, None
    if cache_miss is None:
        cache_miss = max(0, prompt_tok - cache_read)
    elif type(cache_miss) is not int or cache_miss < 0:
        return False, None, None, None, None, None
    cache_write = usage.get("cache_creation_input_tokens")
    if cache_write is None:
        cache_write = 0
    if type(cache_write) is not int or cache_write < 0:
        return False, None, None, None, None, None
    return True, prompt_tok, cache_read, cache_miss, cache_write, comp_tok


def resolve_canonical_model_id(
    configured_model_id: str,
    resolved_model_id: str | None = None,
    *,
    usage_role: str = "main_agent",
    canonical_model_id: str | None = None,
    model_id_map: Mapping[str, str] | None = None,
) -> str:
    """Resolve canonical billing model_id while preserving raw configured/resolved IDs."""
    if canonical_model_id and canonical_model_id.strip():
        return canonical_model_id.strip()
    if model_id_map:
        for candidate in (configured_model_id, resolved_model_id or ""):
            if candidate and candidate in model_id_map:
                return str(model_id_map[candidate])
    cfg_low = configured_model_id.strip().casefold()
    res_low = (resolved_model_id or "").strip().casefold()
    if usage_role == "baseline_coact" and (
        "coact" in cfg_low
        or "qwen3.5" in cfg_low
        or "coact" in res_low
        or "qwen3.5" in res_low
    ):
        return "Kndy666/CoACT"
    if configured_model_id.startswith("openai/"):
        stripped = configured_model_id[len("openai/") :]
        if stripped:
            return stripped
    return configured_model_id or (resolved_model_id or "")


@dataclass
class ProxyServerHandle:
    """Running loopback telemetry proxy handle."""

    server: socketserver.TCPServer
    thread: threading.Thread
    port: int
    log_path: Path
    usage_role: str = "main_agent"
    _drain_fn: Callable[[float], None] | None = field(default=None, repr=False)

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}/v1"

    def close(self, drain_timeout: float = 30.0) -> None:
        self.server.shutdown()
        if self._drain_fn is not None:
            self._drain_fn(drain_timeout)
        self.server.server_close()
        self.thread.join(timeout=5.0)


class _ReusableTCPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def start_telemetry_proxy(
    *,
    upstream_base_url: str,
    log_path: Path,
    usage_role: str = "main_agent",
    default_headers: Mapping[str, str] | None = None,
    port: int = 0,
    canonical_model_id: str | None = None,
    model_id_map: Mapping[str, str] | None = None,
) -> ProxyServerHandle:
    """Start a local transparent OpenAI-compatible proxy that logs 1:1 physical requests.

    Guarantees (P0-20 / P0-21):
    - Persists ``status="pending", revision=0`` before dispatching to upstream.
    - Persists ``status="completed"|"error", revision=1`` upon terminal response.
    - Binds ``usage_role`` strictly to the proxy instance (ignores client override headers).
    - Preserves ``configured_model_id`` to upstream while mapping canonical billing ``model_id``.
    - Drains all in-flight requests before ``close()`` returns.
    """
    if usage_role not in VALID_USAGE_ROLES:
        raise ValueError(f"invalid usage_role={usage_role!r}")
    assert_non_claude_target(None, upstream_base_url)

    log_path.parent.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()
    inflight_cond = threading.Condition()
    inflight_count = 0
    upstream_clean = upstream_base_url.rstrip("/")
    extra_headers = dict(default_headers or {})
    frozen_map = dict(model_id_map or {})

    def _drain_inflight(timeout_s: float) -> None:
        deadline = time.monotonic() + max(0.0, timeout_s)
        with inflight_cond:
            while inflight_count > 0:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                inflight_cond.wait(timeout=remaining)

    def _append_row(row: Mapping[str, Any]) -> None:
        line = json.dumps(dict(row), ensure_ascii=False, sort_keys=True) + "\n"
        with lock:
            with log_path.open("a", encoding="utf-8") as fh:
                fh.write(line)
                fh.flush()
                try:
                    os.fsync(fh.fileno())
                except OSError:
                    pass

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_GET(self) -> None:  # noqa: N802
            if self.path in ("/health", "/v1/health"):
                body = json.dumps({"status": "ok", "usage_role": usage_role}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_POST(self) -> None:  # noqa: N802
            nonlocal inflight_count
            with inflight_cond:
                inflight_count += 1
            try:
                self._handle_post()
            finally:
                with inflight_cond:
                    inflight_count -= 1
                    if inflight_count == 0:
                        inflight_cond.notify_all()

        def _handle_post(self) -> None:
            started = time.monotonic()
            started_at = _utc_now_iso()
            req_id = f"req_{uuid.uuid4().hex[:12]}"
            length = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(length) if length > 0 else b""
            req_json: dict[str, Any] = {}
            try:
                parsed_body = json.loads(raw_body.decode("utf-8"))
                if isinstance(parsed_body, dict):
                    req_json = parsed_body
            except (UnicodeDecodeError, json.JSONDecodeError):
                pass

            configured_model = str(req_json.get("model") or "")
            # Strict port/instance-bound role: client headers cannot override usage_role.
            role = usage_role

            try:
                assert_non_claude_target(configured_model, upstream_clean)
            except ClaudeModelBlockedError as exc:
                wall_ms = round((time.monotonic() - started) * 1000.0, 2)
                _append_row(
                    {
                        "request_id": req_id,
                        "attempt_id": req_id,
                        "revision": 1,
                        "lifecycle": "terminal",
                        "status": "error",
                        "usage_role": role,
                        "configured_model_id": configured_model,
                        "resolved_model_id": None,
                        "model": configured_model,
                        "model_id": configured_model,
                        "http_status": 403,
                        "blocked_reason": str(exc),
                        "billing_available": False,
                        "prompt_tokens": None,
                        "cache_read_tokens": None,
                        "cache_miss_tokens": None,
                        "cache_write_tokens": None,
                        "completion_tokens": None,
                        "started_at": started_at,
                        "ended_at": _utc_now_iso(),
                        "wall_ms": wall_ms,
                    }
                )
                err_bytes = json.dumps({"error": {"message": str(exc)}}).encode("utf-8")
                self.send_response(403)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(err_bytes)))
                self.end_headers()
                self.wfile.write(err_bytes)
                return

            pending_canonical = resolve_canonical_model_id(
                configured_model,
                None,
                usage_role=role,
                canonical_model_id=canonical_model_id,
                model_id_map=frozen_map,
            )
            # Persist pending revision=0 BEFORE dispatching to upstream (P0-21).
            _append_row(
                {
                    "request_id": req_id,
                    "attempt_id": req_id,
                    "revision": 0,
                    "lifecycle": "pending",
                    "status": "pending",
                    "usage_role": role,
                    "configured_model_id": configured_model,
                    "resolved_model_id": None,
                    "model": pending_canonical,
                    "model_id": pending_canonical,
                    "http_status": None,
                    "billing_available": False,
                    "prompt_tokens": None,
                    "cache_read_tokens": None,
                    "cache_miss_tokens": None,
                    "cache_write_tokens": None,
                    "completion_tokens": None,
                    "started_at": started_at,
                    "ended_at": None,
                    "wall_ms": None,
                }
            )

            rel_path = self.path
            if rel_path.startswith("/v1/"):
                rel_path = rel_path[3:]
            target_url = f"{upstream_clean}{rel_path}"

            fwd_headers = {
                "Content-Type": self.headers.get("Content-Type", "application/json"),
            }
            auth = self.headers.get("Authorization")
            if auth:
                fwd_headers["Authorization"] = auth
            fwd_headers.update(extra_headers)

            req = urllib.request.Request(
                target_url, data=raw_body, headers=fwd_headers, method="POST"
            )
            status_code = 502
            resp_bytes = b""
            resp_content_type = "application/json"
            try:
                with urllib.request.urlopen(req, timeout=180) as resp:
                    status_code = int(resp.status)
                    resp_bytes = resp.read()
                    resp_content_type = resp.headers.get("Content-Type", "application/json")
            except urllib.error.HTTPError as exc:
                status_code = int(exc.code)
                resp_bytes = exc.read()
                resp_content_type = exc.headers.get("Content-Type", "application/json")
            except OSError as exc:
                status_code = 502
                resp_bytes = json.dumps({"error": {"message": str(exc)}}).encode("utf-8")

            wall_ms = round((time.monotonic() - started) * 1000.0, 2)
            billing_ok = False
            p_tok = c_read = c_miss = c_write = comp_tok = None
            resolved_model: str | None = None
            try:
                resp_json = json.loads(resp_bytes.decode("utf-8"))
                if isinstance(resp_json, Mapping):
                    billing_ok, p_tok, c_read, c_miss, c_write, comp_tok = parse_openai_usage(
                        resp_json
                    )
                    if isinstance(resp_json.get("model"), str) and resp_json["model"].strip():
                        resolved_model = resp_json["model"].strip()
            except (UnicodeDecodeError, json.JSONDecodeError):
                pass

            billing_model = resolve_canonical_model_id(
                configured_model,
                resolved_model,
                usage_role=role,
                canonical_model_id=canonical_model_id,
                model_id_map=frozen_map,
            )
            term_status = "completed" if 200 <= status_code < 300 else "error"
            _append_row(
                {
                    "request_id": req_id,
                    "attempt_id": req_id,
                    "revision": 1,
                    "lifecycle": "terminal",
                    "status": term_status,
                    "usage_role": role,
                    "configured_model_id": configured_model,
                    "resolved_model_id": resolved_model,
                    "model": billing_model,
                    "model_id": billing_model,
                    "http_status": status_code,
                    "billing_available": billing_ok,
                    "prompt_tokens": p_tok,
                    "cache_read_tokens": c_read,
                    "cache_miss_tokens": c_miss,
                    "cache_write_tokens": c_write,
                    "completion_tokens": comp_tok,
                    "started_at": started_at,
                    "ended_at": _utc_now_iso(),
                    "wall_ms": wall_ms,
                }
            )
            self.send_response(status_code)
            self.send_header("Content-Type", resp_content_type)
            self.send_header("Content-Length", str(len(resp_bytes)))
            self.end_headers()
            self.wfile.write(resp_bytes)

    srv = _ReusableTCPServer(("127.0.0.1", port), Handler)
    actual_port = int(srv.server_address[1])
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    return ProxyServerHandle(
        server=srv,
        thread=thread,
        port=actual_port,
        log_path=log_path,
        usage_role=usage_role,
        _drain_fn=_drain_inflight,
    )


__all__ = [
    "ClaudeModelBlockedError",
    "DEFAULT_PRICING_PATH",
    "ProxyServerHandle",
    "VALID_USAGE_ROLES",
    "assert_non_claude_target",
    "compute_request_cost_usd",
    "load_pricing_table",
    "parse_openai_usage",
    "resolve_canonical_model_id",
    "start_telemetry_proxy",
]
