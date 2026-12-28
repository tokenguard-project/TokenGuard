"""Assemble host-native semantic judges and adapt them to online governance."""

from __future__ import annotations

import json
import os
import threading
from collections.abc import Callable, Mapping
from contextvars import copy_context
from dataclasses import dataclass, replace
from functools import partial
from time import monotonic
from typing import Any
from weakref import finalize

from src.engine.detection.redundancy.ineff_semantic_verifier import parse_verdict
from src.engine.detection.redundancy.online_runtime import DEEPSEEK_CHAT_USAGE_PROTOCOL
from src.engine.mining.causal.analysis_provider import (
    DeepSeekProvider,
    ProviderCallResult,
)

from .config import (
    DEFAULT_API_KEY_ENV,
    DEFAULT_SEMANTIC_TIMEOUT_MS,
    PluginConfig,
    SemanticConfig,
)
from .host_metadata import PRODUCT_HOSTS
from .judge_api import create_custom_api_backend, create_host_env_api_backend
from .judge_contracts import (
    HostContext,
    JudgeBudget,
    JudgeDiagnostics,
    JudgePurpose,
    JudgeRequest,
    JudgeResult,
    SemanticJudgeBackend,
)
from .judge_metering import JudgeMeter
from .judge_native import create_native_cli_backend
from .judge_router import JudgeRouter
from .judge_scheduler import JudgeJobHandle, JudgeScheduler

__all__ = [
    "FAST_API_FIRST_WRITE_BAN_WAIT_MS",
    "HOST_CLI_JOB_TIMEOUT_MS",
    "JudgeF6ClientAdapter",
    "JudgeRuntimeBundle",
    "build_judge_router",
]

HOST_CLI_JOB_TIMEOUT_MS: int = 30_000
FAST_API_FIRST_WRITE_BAN_WAIT_MS: int = 500
_DEFAULT_SEMANTIC_CONFIG = SemanticConfig()


def build_judge_router(
    cfg: PluginConfig,
    *,
    environ: Mapping[str, str] | None = None,
    host_api_overrides: Mapping[str, SemanticJudgeBackend] | None = None,
    host_cli_overrides: Mapping[str, SemanticJudgeBackend] | None = None,
) -> JudgeRouter:
    env = os.environ if environ is None else environ
    semantic = cfg.semantic
    api_backends: dict[str, SemanticJudgeBackend] = {}
    cli_backends: dict[str, SemanticJudgeBackend] = {}
    for host in PRODUCT_HOSTS:
        model = semantic.hosts[host]["model"]
        api_backend = create_host_env_api_backend(host, environ=env, model_override=model)
        if api_backend is not None:
            api_backends[host] = api_backend
        cli_backend = create_native_cli_backend(host, model_override=model)
        if cli_backend is not None:
            cli_backends[host] = cli_backend
    api_backends.update(host_api_overrides or {})
    cli_backends.update(host_cli_overrides or {})

    spec = semantic.api_fallback
    fallback_env = env
    if spec is None and (cfg.api_key is not None or cfg.api_key_env != DEFAULT_API_KEY_ENV):
        spec = {
            "provider": "openai_compatible",
            "protocol": "chat_completions",
            "api_key_env": cfg.api_key_env,
            "base_url": cfg.api_base_url,
            "model": cfg.semantic_model,
        }
        if cfg.api_key is not None:
            fallback_env = {**env, cfg.api_key_env: cfg.api_key}
        # An auto router only considers a fallback when its configuration names one.
        if fallback_env.get(cfg.api_key_env, "").strip():
            try:
                semantic = replace(semantic, api_fallback=spec)
            except ValueError:
                spec = None
        else:
            spec = None
    custom = create_custom_api_backend(spec, environ=fallback_env) if spec is not None else None
    return JudgeRouter(
        semantic_config=semantic,
        host_api_backends=api_backends,
        host_cli_backends=cli_backends,
        custom_backend=custom,
        fallback_backend=custom,
    )


def _record_attempt(
    meter: JudgeMeter, request: JudgeRequest, result: JudgeResult, stale: bool
) -> None:
    # Scheduler rejections and the deterministic route have no physical usage.
    if not result.attempt_id or result.backend_kind == "deterministic":
        return
    meter.record_attempt(
        result,
        host=request.host,
        root_session_id=request.root_session_id,
        scope_id=request.scope_id,
        purpose=request.purpose,
        stale=stale,
    )


def _complete_attempt(
    meter: JudgeMeter, request: JudgeRequest, result: JudgeResult, stale: bool
) -> None:
    _record_attempt(meter, request, result, stale)
    emit = request.metadata.get("emit_attempt")
    if emit is not None and result.backend_kind != "deterministic":
        emit(result)


def _close_runtime(scheduler: JudgeScheduler, owned_router: JudgeRouter | None) -> None:
    scheduler.shutdown()
    if owned_router is not None:
        owned_router.close()


class JudgeRuntimeBundle:
    """Manage one governed scope's scheduler and auxiliary judge usage."""

    def __init__(
        self,
        cfg: PluginConfig,
        *,
        context: HostContext,
        router: JudgeRouter,
        generation: int = 1,
        owns_router: bool = True,
    ) -> None:
        self.router = router
        self.meter = JudgeMeter()
        self.host = context.host
        self.context = context
        self.generation = generation
        self.model_tier = cfg.semantic.model_tier
        info = router.diagnostics(self.host, self.context)
        self.active_backend_kind = info.active_backend_kind
        is_slow_cli = self.active_backend_kind == "host_cli"

        # Slow subprocess CLI backends (e.g. codex exec taking 14-22s) must
        # never synchronously block hooks, and need a realistic background timeout.
        if is_slow_cli:
            self.first_write_ban_wait_ms = 0
            if (
                cfg.semantic.job_timeout_ms == _DEFAULT_SEMANTIC_CONFIG.job_timeout_ms
                and cfg.semantic_timeout_ms == DEFAULT_SEMANTIC_TIMEOUT_MS
            ):
                effective_timeout_ms = HOST_CLI_JOB_TIMEOUT_MS
            else:
                effective_timeout_ms = min(cfg.semantic_timeout_ms, cfg.semantic.job_timeout_ms)
        else:
            if (
                cfg.semantic.first_write_ban_wait_ms
                == _DEFAULT_SEMANTIC_CONFIG.first_write_ban_wait_ms
            ):
                self.first_write_ban_wait_ms = FAST_API_FIRST_WRITE_BAN_WAIT_MS
            else:
                self.first_write_ban_wait_ms = cfg.semantic.first_write_ban_wait_ms
            effective_timeout_ms = min(cfg.semantic_timeout_ms, cfg.semantic.job_timeout_ms)

        scheduler_semantic = (
            replace(cfg.semantic, job_timeout_ms=effective_timeout_ms)
            if effective_timeout_ms != cfg.semantic.job_timeout_ms
            else cfg.semantic
        )
        self.budget = JudgeBudget(
            max_input_tokens=cfg.semantic.max_input_tokens,
            max_output_tokens=cfg.semantic.max_output_tokens,
            timeout_ms=effective_timeout_ms,
        )
        self._epoch_lock = threading.Lock()
        self._request_epoch = 1
        self.scheduler = JudgeScheduler(
            router,
            semantic_config=scheduler_semantic,
            on_result=partial(_complete_attempt, self.meter),
        )
        self._close = finalize(
            self, _close_runtime, self.scheduler, router if owns_router else None
        )

    @property
    def is_slow_cli(self) -> bool:
        return self.active_backend_kind == "host_cli"

    @property
    def request_epoch(self) -> int:
        with self._epoch_lock:
            return self._request_epoch

    def set_request_epoch(self, epoch: int) -> int:
        with self._epoch_lock:
            if epoch > self._request_epoch:
                self._request_epoch = epoch
            return self._request_epoch

    def advance_request_epoch(self) -> int:
        with self._epoch_lock:
            self._request_epoch += 1
            return self._request_epoch

    def create_f6_client(self) -> JudgeF6ClientAdapter:
        return JudgeF6ClientAdapter(self)

    def create_intent_provider(self, client: JudgeF6ClientAdapter) -> _JudgeIntentProvider:
        return _JudgeIntentProvider(client)

    def submit_prefetch(self, request: JudgeRequest) -> JudgeJobHandle:
        return self.scheduler.submit(request, context=self.context)

    def diagnostics(self) -> JudgeDiagnostics:
        return self.router.diagnostics(self.host, self.context)

    def close(self) -> None:
        self._close()


@dataclass(frozen=True)
class _AttemptBinding:
    emit: Callable[[Mapping[str, object]], None]
    next_id: Callable[[], str]
    deadline: Callable[[], float]

    def capture(self, purpose: JudgePurpose) -> Callable[[JudgeResult], None]:
        attempt_id = self.next_id()
        context = copy_context()
        emitted = False
        emit_lock = threading.Lock()

        def emit(result: JudgeResult) -> None:
            nonlocal emitted
            with emit_lock:
                if emitted:
                    return
                emitted = True
            usage = result.usage
            counters: dict[str, Any] = {}
            payload: dict[str, Any] = {
                "attempt_id": attempt_id,
                "role": "provider" if purpose == "legacy_intent" else "verifier",
                "model_id": result.actual_model or result.requested_model,
                "revision": 1,
                "status": "ok"
                if result.ok
                else "timeout"
                if result.status == "timeout"
                else "error",
                "latency_ms": result.latency_ms,
            }
            if usage is not None and usage.measurement_kind != "unavailable":
                counters = {
                    "prompt_tokens": usage.input_tokens,
                    "completion_tokens": usage.output_tokens,
                    "prompt_cache_hit_tokens": usage.cache_read_tokens,
                    "cache_write_tokens": usage.cache_write_tokens,
                }
                if usage.cache_write_tokens == 0:
                    payload["usage_protocol"] = DEEPSEEK_CHAT_USAGE_PROTOCOL
            payload["usage"] = counters
            context.run(self.emit, payload)

        return emit


_JSON_ONLY = "You output only valid JSON objects. Never use Markdown, prose, code fences, or explanations outside JSON."
_PARSER_PURPOSES: Mapping[str, JudgePurpose] = {
    "parse_request_kind": "request_kind",
    "parse_checked_items": "finish",
    "parse_items": "finish",
    "parse_subagent_dispatch_drift": "dispatch_drift",
}


class JudgeF6ClientAdapter:
    """Run the governor's JSON verifier calls on the judge scheduler."""

    def __init__(self, runtime: JudgeRuntimeBundle) -> None:
        self._runtime = runtime
        info = runtime.diagnostics()
        self.model_id = info.resolved_model or info.active_backend_id
        self.backend_kind = info.active_backend_kind
        self._attempt_binding: _AttemptBinding | None = None

    @property
    def is_slow_cli(self) -> bool:
        return self._runtime.is_slow_cli

    def set_request_epoch(self, epoch: int) -> int:
        return self._runtime.set_request_epoch(epoch)

    def advance_request_epoch(self) -> int:
        return self._runtime.advance_request_epoch()

    def bind_attempt_sink(
        self,
        *,
        emit: Callable[[Mapping[str, object]], None],
        next_id: Callable[[], str],
        deadline: Callable[[], float],
    ) -> None:
        if not (callable(emit) and callable(next_id) and callable(deadline)):
            raise TypeError("emit, next_id and deadline must be callable")
        self._attempt_binding = _AttemptBinding(emit, next_id, deadline)

    @property
    def total_usage(self) -> dict[str, Any]:
        return self._runtime.meter.to_aux_usage_dict(self._runtime.context.root_session_id)

    def _infer(
        self,
        messages: tuple[Mapping[str, str], ...],
        *,
        purpose: JudgePurpose,
        reasoning: bool = False,
        max_output_tokens: int | None = None,
        timeout_seconds: float | None = None,
        request_epoch: int | None = None,
    ) -> JudgeResult | None:
        runtime = self._runtime
        context = runtime.context
        budget = runtime.budget
        timeout_ms = budget.timeout_ms
        if timeout_seconds is not None:
            timeout_ms = min(timeout_ms, int(timeout_seconds * 1000))
        binding = self._attempt_binding
        if binding is not None:
            remaining_ms = (binding.deadline() - monotonic()) * 1000
            timeout_ms = int(max(0, min(timeout_ms, remaining_ms)))
        if timeout_ms <= 0:
            return None
        output_limit = min(budget.max_output_tokens, max_output_tokens or budget.max_output_tokens)
        metadata: dict[str, Any] = {"reasoning": reasoning}
        if binding is not None:
            metadata["emit_attempt"] = binding.capture(purpose)
        epoch = (
            runtime.set_request_epoch(request_epoch)
            if request_epoch is not None and request_epoch > 0
            else runtime.request_epoch
        )
        request = JudgeRequest(
            host=context.host,
            purpose=purpose,
            messages=messages,
            root_session_id=context.root_session_id,
            scope_id=context.scope_id,
            actor_id=context.scope_id,
            surface=context.surface,
            generation=runtime.generation,
            request_epoch=epoch,
            budget=replace(
                budget,
                timeout_ms=timeout_ms,
                max_output_tokens=output_limit,
            ),
            model_tier=runtime.model_tier,
            # Include caller options which can affect the response in the cache identity.
            prompt_version=f"legacy-json-v1:{reasoning}:{output_limit}",
            metadata=metadata,
        )
        wait_deadline = monotonic() + timeout_ms / 1000
        result = runtime.submit_prefetch(request).wait(timeout_ms)
        if result is not None and (result.ok or monotonic() < wait_deadline):
            # The scheduler can publish before its callback runs. Record here
            # as well to make usage visible immediately, deduped by attempt ID.
            _record_attempt(runtime.meter, request, result, stale=False)
        return result

    def verify_json(
        self,
        prompt: str | None = None,
        parse: Callable[[str], dict[str, Any]] | None = None,
        *,
        reasoning: bool = True,
        system_prompt: str | None = None,
        user_prompt: str | None = None,
        request_epoch: int | None = None,
    ) -> dict[str, Any] | None:
        if user_prompt is None:
            user_prompt = prompt
            parse = parse or parse_verdict
        if user_prompt is None:
            return None
        purpose = _PARSER_PURPOSES.get(getattr(parse, "__name__", ""), "staged_v2")
        try:
            result = self._infer(
                (
                    {"role": "system", "content": system_prompt or _JSON_ONLY},
                    {"role": "user", "content": user_prompt},
                ),
                purpose=purpose,
                reasoning=reasoning,
                request_epoch=request_epoch,
            )
            if result is None or not result.ok or result.parsed is None:
                return None
            # Reuse the validated object so fenced provider output can be
            # passed to existing strict JSON parsers as well.
            payload = dict(result.parsed)
            return payload if parse is None else parse(json.dumps(payload, ensure_ascii=False))
        except Exception:
            return None

    def close(self) -> None:
        self._runtime.close()


class _JudgeIntentProvider(DeepSeekProvider):
    """Reuse intent prompting and validation with the judge transport."""

    # The governor reserves intent calls at the provider entry point. The
    # shared adapter projects completed physical attempts into its ledger.
    bind_attempt_sink = None

    def __init__(self, client: JudgeF6ClientAdapter) -> None:
        self._judge = client
        self._model = client.model_id
        self._api_key = True  # The inherited intent methods use this as an availability flag.
        self.transport = client._runtime.router
        self.enable_online_compat()

    def _post(
        self,
        messages: list[dict],
        *,
        max_tokens: int = 500,
        response_format: dict | None = None,
        timeout_seconds: float | None = None,
        thinking: str | None = None,
    ) -> ProviderCallResult:
        try:
            result = self._judge._infer(
                tuple(messages),
                purpose="legacy_intent",
                max_output_tokens=max_tokens,
                timeout_seconds=timeout_seconds,
            )
            if result is None:
                return ProviderCallResult(None, "timeout")
            if not result.ok:
                return ProviderCallResult(None, result.status)
            return ProviderCallResult(json.dumps(result.parsed, ensure_ascii=False))
        except Exception:
            return ProviderCallResult(None, "error")

    def close(self) -> None:
        self._judge.close()
