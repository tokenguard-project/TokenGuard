"""Resolve and execute semantic judge routes for the current host."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from threading import Lock
from time import monotonic
from uuid import uuid4

from .config import SemanticConfig
from .judge_contracts import (
    BackendCapabilities,
    BackendKind,
    CancellationToken,
    HostContext,
    JudgeDiagnostics,
    JudgeRequest,
    JudgeResult,
    ModelResolution,
    ModelTier,
    RoutePlan,
    RouteStep,
    SemanticJudgeBackend,
)

__all__ = ["DeterministicOnlyBackend", "JudgeRouter"]

_SAFE_FALLTHROUGH = {"unavailable", "auth_required", "unsafe_isolation"}
_RECOVERABLE_FALLTHROUGH = {"error", "rate_limited"}
_CIRCUIT_COOLDOWN_S = 60.0


class DeterministicOnlyBackend:
    backend_id = "deterministic"
    backend_kind: BackendKind = "deterministic"

    def probe(self, context: HostContext) -> BackendCapabilities:
        return BackendCapabilities(self.backend_id, self.backend_kind, context.host, True)

    def resolve_model(
        self, context: HostContext, tier: ModelTier = "cheap"
    ) -> ModelResolution | None:
        return None

    def infer(
        self,
        request: JudgeRequest,
        *,
        deadline: float,
        cancel: CancellationToken | None = None,
    ) -> JudgeResult:
        return JudgeResult(
            status="unavailable",
            backend_id=self.backend_id,
            backend_kind=self.backend_kind,
            attempt_id=request.attempt_id,
            failure_reason="local_only_mode",
        )

    def close(self) -> None:
        pass


@dataclass
class _BackendHealth:
    calls_total: int = 0
    calls_ok: int = 0
    calls_failed: int = 0
    consecutive_failures: int = 0
    open_until: float = 0.0


class JudgeRouter:
    def __init__(
        self,
        *,
        semantic_config: SemanticConfig,
        host_api_backends: Mapping[str, SemanticJudgeBackend] | None = None,
        host_cli_backends: Mapping[str, SemanticJudgeBackend] | None = None,
        custom_backend: SemanticJudgeBackend | None = None,
        fallback_backend: SemanticJudgeBackend | None = None,
        probe_cache_ttl_s: float = 60.0,
    ) -> None:
        self._config = semantic_config
        self._host_api = dict(host_api_backends or {})
        self._host_cli = dict(host_cli_backends or {})
        self._custom = custom_backend
        self._fallback = fallback_backend
        self._deterministic: SemanticJudgeBackend = DeterministicOnlyBackend()
        self._probe_ttl = probe_cache_ttl_s
        self._probe_cache: dict[tuple[str, str], tuple[float, BackendCapabilities]] = {}
        self._probe_generation = 0
        self._health: dict[tuple[str, str], _BackendHealth] = {}
        self._lock = Lock()
        self._closed = False

    def _candidates(self, host: str) -> tuple[SemanticJudgeBackend, ...]:
        with self._lock:
            if self._closed:
                return (self._deterministic,)
        mode = self._config.backend
        candidates: list[SemanticJudgeBackend | None] = []
        if mode == "custom":
            candidates.append(self._custom)
        elif mode in ("native", "auto"):
            if self._config.allow_host_env_credentials:
                candidates.append(self._host_api.get(host))
            if self._config.allow_host_native:
                candidates.append(self._host_cli.get(host))
            if mode == "auto" and self._config.api_fallback:
                candidates.append(self._fallback)
        seen = {self._deterministic.backend_id}
        unique: list[SemanticJudgeBackend] = []
        for backend in candidates:
            if backend is not None and backend.backend_id not in seen:
                seen.add(backend.backend_id)
                unique.append(backend)
        return (*unique, self._deterministic)

    def _probe(self, backend: SemanticJudgeBackend, context: HostContext) -> BackendCapabilities:
        key = (backend.backend_id, context.host)
        with self._lock:
            cached = self._probe_cache.get(key)
            if cached is not None and monotonic() < cached[0]:
                return cached[1]
            generation = self._probe_generation
        try:
            capabilities = backend.probe(context)
        except Exception:
            capabilities = BackendCapabilities(
                backend.backend_id,
                backend.backend_kind,
                context.host,
                False,
                reason="probe_failed",
            )
        if capabilities.host is not None and capabilities.host != context.host:
            capabilities = replace(capabilities, available=False, reason="host_mismatch")
        with self._lock:
            if generation == self._probe_generation and not self._closed:
                self._probe_cache[key] = (monotonic() + self._probe_ttl, capabilities)
        return capabilities

    def invalidate_probe_cache(self) -> None:
        with self._lock:
            self._probe_generation += 1
            self._probe_cache.clear()

    def _resolve(
        self, context: HostContext, tier: ModelTier
    ) -> tuple[list[tuple[SemanticJudgeBackend, RouteStep]], tuple[BackendCapabilities, ...]]:
        routes: list[tuple[SemanticJudgeBackend, RouteStep]] = []
        capabilities: list[BackendCapabilities] = []
        for backend in self._candidates(context.host):
            probe = self._probe(backend, context)
            if probe.available:
                try:
                    model = backend.resolve_model(context, tier)
                except Exception:
                    probe = replace(probe, available=False, reason="model_resolution_failed")
                else:
                    routes.append(
                        (backend, RouteStep(backend.backend_id, backend.backend_kind, model))
                    )
            capabilities.append(probe)
        return routes, tuple(capabilities)

    def resolve(self, context: HostContext) -> RoutePlan:
        routes, _ = self._resolve(context, self._config.model_tier)
        return RoutePlan(
            host=context.host,
            mode=self._config.backend,
            steps=tuple(step for _, step in routes),
            fallback_reason=self._fallback_reason(routes[0][1].backend_kind),
        )

    def _fallback_reason(self, kind: BackendKind) -> str | None:
        if kind == "deterministic":
            if self._config.backend == "local_only":
                return "local_only_mode"
            return "no_available_backend"
        return None

    def execute(
        self,
        request: JudgeRequest,
        *,
        context: HostContext,
        deadline: float,
        cancel: CancellationToken | None = None,
    ) -> JudgeResult:
        if request.host != context.host:
            return JudgeResult(
                status="unavailable", attempt_id=request.attempt_id, failure_reason="host_mismatch"
            )
        if cancel is not None and cancel.is_cancelled:
            return JudgeResult(status="cancelled", attempt_id=request.attempt_id)
        with self._lock:
            if self._closed:
                return JudgeResult(
                    status="unavailable",
                    attempt_id=request.attempt_id,
                    failure_reason="router_closed",
                )
        if monotonic() >= deadline:
            return JudgeResult(status="expired", attempt_id=request.attempt_id)

        routes, _ = self._resolve(context, request.model_tier)
        attempted = False
        for index, (backend, step) in enumerate(routes):
            if cancel is not None and cancel.is_cancelled:
                return JudgeResult(status="cancelled", attempt_id=request.attempt_id)
            if monotonic() >= deadline:
                return JudgeResult(status="expired", attempt_id=request.attempt_id)

            key = (backend.backend_id, context.host)
            with self._lock:
                if self._closed:
                    return JudgeResult(
                        status="unavailable",
                        attempt_id=request.attempt_id,
                        failure_reason="router_closed",
                    )
                health = self._health.setdefault(key, _BackendHealth())
                if health.open_until > monotonic():
                    continue
                health.calls_total += 1

            attempt_id = request.attempt_id
            if backend is not self._deterministic:
                attempt_id = (attempt_id if not attempted else "") or uuid4().hex
                attempted = True
            dispatched = replace(request, attempt_id=attempt_id)
            if context.environ and "_host_environ" not in dispatched.metadata:
                dispatched = replace(
                    dispatched,
                    metadata={**dispatched.metadata, "_host_environ": context.environ},
                )
            try:
                result = backend.infer(dispatched, deadline=deadline, cancel=cancel)
            except Exception:
                result = JudgeResult(status="error", failure_reason="backend_exception")
            result = replace(
                result,
                attempt_id=attempt_id,
                backend_id=backend.backend_id,
                backend_kind=backend.backend_kind,
                requested_model=result.requested_model
                or (step.model.resolved_model if step.model else None),
            )
            with self._lock:
                self._record_result(health, result)
            # A reported usage record can indicate a billable call even when
            # the backend reports a status that would normally permit fallback.
            if backend is self._deterministic or result.usage is not None:
                return result
            if result.status in _SAFE_FALLTHROUGH:
                continue
            has_real_fallback = any(
                candidate is not self._deterministic for candidate, _ in routes[index + 1 :]
            )
            if result.status in _RECOVERABLE_FALLTHROUGH and has_real_fallback:
                continue
            return result

        # The deterministic route normally terminates the loop.
        return self._deterministic.infer(request, deadline=deadline, cancel=cancel)

    @staticmethod
    def _record_result(health: _BackendHealth, result: JudgeResult) -> None:
        if result.ok:
            health.calls_ok += 1
            health.consecutive_failures = 0
            return
        health.calls_failed += 1
        if result.backend_kind == "deterministic" or result.status in {"cancelled", "expired"}:
            return
        health.consecutive_failures += 1
        if result.status == "rate_limited" and result.retry_after_s is not None:
            health.open_until = max(health.open_until, monotonic() + result.retry_after_s)
        if health.consecutive_failures >= 3:
            health.open_until = max(health.open_until, monotonic() + _CIRCUIT_COOLDOWN_S)
            health.consecutive_failures = 0

    def diagnostics(self, host: str, context: HostContext | None = None) -> JudgeDiagnostics:
        context = HostContext(host) if context is None else context
        if context.host != host:
            raise ValueError("diagnostics context must match the requested host")
        routes, capabilities = self._resolve(context, self._config.model_tier)
        with self._lock:
            now = monotonic()
            health = {
                probe.backend_id: self._health.get((probe.backend_id, host), _BackendHealth())
                for probe in capabilities
            }
            open_ids = {
                backend_id for backend_id, state in health.items() if state.open_until > now
            }
            active = next(step for _, step in routes if step.backend_id not in open_ids)
            return JudgeDiagnostics(
                host=host,
                active_backend_id=active.backend_id,
                active_backend_kind=active.backend_kind,
                resolved_model=active.model.resolved_model if active.model else None,
                available_backends=capabilities,
                circuit_open=bool(open_ids),
                calls_total=sum(state.calls_total for state in health.values()),
                calls_ok=sum(state.calls_ok for state in health.values()),
                calls_failed=sum(state.calls_failed for state in health.values()),
                fallback_reason=self._fallback_reason(active.backend_kind),
            )

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._probe_cache.clear()
        backends = (
            *self._host_api.values(),
            *self._host_cli.values(),
            self._custom,
            self._fallback,
            self._deterministic,
        )
        for backend in {
            id(backend): backend for backend in backends if backend is not None
        }.values():
            try:
                backend.close()
            except Exception:
                continue
