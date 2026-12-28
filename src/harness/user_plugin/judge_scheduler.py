"""Run semantic judge jobs on bounded daemon workers."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from heapq import heappop, heappush
from itertools import count
from threading import TIMEOUT_MAX, Condition, Event, Thread, current_thread
from time import monotonic
from uuid import uuid4

from .config import SemanticConfig
from .judge_contracts import (
    CancellationToken,
    HostContext,
    JudgeCacheKey,
    JudgeRequest,
    JudgeResult,
    JudgeStatus,
)
from .judge_router import JudgeRouter

__all__ = ["JudgeJobHandle", "JudgeScheduler"]

_Root = tuple[str, str]
_Scope = tuple[str, str, str]
_NEGATIVE_CACHE_TTL_S = 15
_RATE_WINDOW_S = 60


@dataclass(eq=False)
class JudgeJobHandle:
    cache_key: JudgeCacheKey
    attempt_id: str
    request_epoch: int
    _finished: Event = field(default_factory=Event, init=False, repr=False)
    _token: CancellationToken = field(default_factory=CancellationToken, init=False, repr=False)
    _result: JudgeResult | None = field(default=None, init=False, repr=False)
    _cancel_pending: Callable[[JudgeJobHandle], None] | None = field(
        default=None, init=False, repr=False
    )

    def done(self) -> bool:
        return self._finished.is_set()

    def result_now(self) -> JudgeResult | None:
        return self._result if self.done() else None

    def wait(self, timeout_ms: int) -> JudgeResult | None:
        timeout = min(max(timeout_ms, 0), int(TIMEOUT_MAX) * 1000) / 1000
        self._finished.wait(timeout)
        return self.result_now()

    def cancel(self) -> None:
        cancel_pending = self._cancel_pending
        if cancel_pending is not None:
            cancel_pending(self)
        elif not self.done():
            self._token.cancel()

    def _finish(self, result: JudgeResult) -> None:
        self._result = result
        self._cancel_pending = None
        self._finished.set()


@dataclass(eq=False)
class _Job:
    handle: JudgeJobHandle
    request: JudgeRequest
    context: HostContext
    root: _Root
    scope: _Scope
    deadline: float


@dataclass
class _RootBudget:
    calls: int = 0
    recent_calls: deque[float] = field(default_factory=deque)
    running: int = 0


@dataclass(frozen=True)
class _CacheEntry:
    scope: _Scope
    result: JudgeResult
    expires_at: float


class JudgeScheduler:
    def __init__(
        self,
        router: JudgeRouter,
        *,
        semantic_config: SemanticConfig,
        on_result: Callable[[JudgeRequest, JudgeResult, bool], None] | None = None,
    ) -> None:
        self._router = router
        self._config = semantic_config
        self._on_result = on_result
        self._condition = Condition()
        self._closed = False
        self._pending: list[_Job] = []
        self._jobs: dict[JudgeCacheKey, _Job] = {}
        self._budgets: dict[_Root, _RootBudget] = {}
        self._latest_epoch: dict[_Scope, int] = {}
        self._latest: dict[tuple[_Scope, str], JudgeCacheKey] = {}
        self._cache: dict[JudgeCacheKey, _CacheEntry] = {}
        self._expirations: list[tuple[float, int, JudgeCacheKey]] = []
        self._expiration_order = count()
        self._workers = tuple(
            Thread(target=self._work, name=f"semantic-judge-{index + 1}", daemon=True)
            for index in range(semantic_config.max_global_inflight)
        )
        for worker in self._workers:
            worker.start()

    def submit(self, request: JudgeRequest, *, context: HostContext) -> JudgeJobHandle:
        submitted = monotonic()
        # Resolve backend and model on a worker. The dispatch key identifies the
        # requested route and keeps scopes distinct even when actor IDs match.
        key = request.cache_key(
            backend_id=f"route:{self._config.backend}:{request.model_tier}:{request.scope_id}",
            model_id=context.host_model_id or "",
        )
        handle = JudgeJobHandle(key, request.attempt_id or uuid4().hex, request.request_epoch)
        if request.host != context.host:
            return self._fail(handle, "unavailable", "host_mismatch")
        root = (request.host, request.root_session_id)
        scope = (*root, request.scope_id)
        with self._condition:
            if self._closed:
                return self._fail(handle, "cancelled", "scheduler_closed")
            epoch = self._latest_epoch.get(scope)
            if epoch is not None and request.request_epoch < epoch:
                return self._fail(handle, "expired", "stale_epoch")
            if epoch != request.request_epoch:
                self._latest_epoch[scope] = request.request_epoch
                for job in tuple(self._jobs.values()):
                    if job.scope == scope:
                        self._cancel_job(job)
            inflight = self._jobs.get(key)
            if inflight is not None:
                return inflight.handle
            cached = self._lookup(key, submitted)
            if cached is not None:
                handle.attempt_id = cached.attempt_id
                handle._finish(cached)
                return handle
            budget = self._budgets.get(root)
            if budget is not None:
                reason = self._budget_reason(budget, submitted)
                if reason is not None:
                    return self._fail(handle, "budget_exhausted", reason)
            if len(self._pending) >= self._config.max_queue_size:
                return self._fail(handle, "budget_exhausted", "queue_full")

            timeout_ms = min(self._config.job_timeout_ms, request.budget.timeout_ms)
            job = _Job(
                handle,
                replace(request, attempt_id=handle.attempt_id),
                context,
                root,
                scope,
                submitted + timeout_ms / 1000,
            )
            handle._cancel_pending = self._cancel_handle
            self._jobs[key] = job
            self._pending.append(job)
            self._condition.notify()
            return handle

    @staticmethod
    def _fail(handle: JudgeJobHandle, status: JudgeStatus, reason: str) -> JudgeJobHandle:
        handle._finish(
            JudgeResult(status=status, attempt_id=handle.attempt_id, failure_reason=reason)
        )
        return handle

    def _lookup(self, key: JudgeCacheKey, now: float) -> JudgeResult | None:
        entry = self._cache.get(key)
        if (
            entry is not None
            and entry.expires_at > now
            and key.request_epoch == self._latest_epoch.get(entry.scope)
        ):
            return entry.result
        return None

    def lookup(self, key: JudgeCacheKey) -> JudgeResult | None:
        with self._condition:
            return self._lookup(key, monotonic())

    def lookup_latest(
        self,
        *,
        host: str,
        root_session_id: str,
        scope_id: str = "main",
        purpose: str = "request_kind",
    ) -> JudgeResult | None:
        with self._condition:
            key = self._latest.get(((host, root_session_id, scope_id), purpose))
            return self._lookup(key, monotonic()) if key is not None else None

    def lookup_inflight(
        self, *, host: str, root_session_id: str, scope_id: str, purpose: str, request_epoch: int
    ) -> JudgeJobHandle | None:
        scope = (host, root_session_id, scope_id)
        with self._condition:
            for job in self._jobs.values():
                if (
                    job.scope == scope
                    and job.request.purpose == purpose
                    and job.request.request_epoch == request_epoch
                    and not job.handle._token.is_cancelled
                ):
                    return job.handle
        return None

    def _cancel_handle(self, handle: JudgeJobHandle) -> None:
        with self._condition:
            job = self._jobs.get(handle.cache_key)
            if job is not None and job.handle is handle:
                self._cancel_job(job)
                self._condition.notify_all()

    def _cancel_job(self, job: _Job) -> bool:
        if job.handle._token.is_cancelled:
            return False
        job.handle._token.cancel()
        if job in self._pending:
            self._pending.remove(job)
            self._jobs.pop(job.handle.cache_key)
            self._fail(job.handle, "cancelled", "job_cancelled")
        return True

    def cancel_scope(self, *, host: str, root_session_id: str, scope_id: str | None = None) -> int:
        root = (host, root_session_id)
        with self._condition:
            cancelled = sum(
                self._cancel_job(job)
                for job in tuple(self._jobs.values())
                if job.root == root and (scope_id is None or job.request.scope_id == scope_id)
            )
            if cancelled:
                self._condition.notify_all()
            return cancelled

    def _budget_reason(self, budget: _RootBudget, now: float) -> str | None:
        if budget.calls >= self._config.max_calls_per_root:
            return "root_call_limit"
        while budget.recent_calls and budget.recent_calls[0] <= now - _RATE_WINDOW_S:
            budget.recent_calls.popleft()
        if len(budget.recent_calls) >= self._config.max_calls_per_minute:
            return "root_rate_limit"
        return None

    def _next_job(self) -> _Job | None:
        """Take an eligible job with the condition held, skipping busy roots."""
        now = monotonic()
        for job in tuple(self._pending):
            budget = self._budgets.setdefault(job.root, _RootBudget())
            reason = self._budget_reason(budget, now)
            if now >= job.deadline or reason is not None:
                self._pending.remove(job)
                self._jobs.pop(job.handle.cache_key)
                if now >= job.deadline:
                    self._fail(job.handle, "expired", "job_deadline")
                else:
                    self._fail(job.handle, "budget_exhausted", reason)
            elif budget.running < self._config.max_root_inflight:
                self._pending.remove(job)
                budget.running += 1
                budget.calls += 1
                budget.recent_calls.append(now)
                return job
        return None

    def _work(self) -> None:
        while True:
            with self._condition:
                job = self._next_job()
                while job is None and not self._closed:
                    next_deadline = min(
                        (pending.deadline for pending in self._pending), default=None
                    )
                    self._condition.wait(
                        None if next_deadline is None else max(0, next_deadline - monotonic())
                    )
                    job = self._next_job()
                if job is None:
                    return
            try:
                result = self._router.execute(
                    job.request,
                    context=job.context,
                    deadline=job.deadline,
                    cancel=job.handle._token,
                )
            except Exception:
                result = JudgeResult(
                    status="error",
                    attempt_id=job.handle.attempt_id,
                    failure_reason="router_exception",
                )
            self._complete(job, result)

    def _complete(self, job: _Job, result: JudgeResult) -> None:
        with self._condition:
            now = monotonic()
            cancelled = job.handle._token.is_cancelled
            stale = cancelled or job.request.request_epoch != self._latest_epoch[job.scope]
            late = now >= job.deadline
            self._budgets[job.root].running -= 1
            self._jobs.pop(job.handle.cache_key)
            while self._expirations and self._expirations[0][0] <= now:
                expires_at, _, key = heappop(self._expirations)
                entry = self._cache.get(key)
                if entry is not None and entry.expires_at == expires_at:
                    self._cache.pop(key)
                    latest = (entry.scope, key.purpose)
                    if self._latest.get(latest) == key:
                        self._latest.pop(latest)
            if stale:
                status = "cancelled" if cancelled else "expired"
                self._fail(job.handle, status, "stale_result")
            elif late and result.ok:
                self._fail(job.handle, "expired", "job_deadline")
            else:
                if not late:
                    self._publish(job, result, now)
                job.handle._finish(result)
            self._condition.notify_all()
        if self._on_result is not None:
            try:
                self._on_result(job.request, result, stale or late)
            except Exception:
                pass

    def _publish(self, job: _Job, result: JudgeResult, now: float) -> None:
        key = job.handle.cache_key
        if result.ok:
            ttl = self._config.cache_ttl_seconds
            self._latest[(job.scope, job.request.purpose)] = key
        elif result.status in {"unavailable", "auth_required"}:
            ttl = _NEGATIVE_CACHE_TTL_S
        else:
            return
        expires_at = now + ttl
        entry = _CacheEntry(job.scope, result, expires_at)
        self._cache[key] = entry
        heappush(self._expirations, (expires_at, next(self._expiration_order), key))
        model_id = result.actual_model or result.requested_model
        if result.backend_id and model_id:
            resolved = replace(key, backend_id=result.backend_id, model_id=model_id)
            if resolved != key:
                self._cache[resolved] = entry
                heappush(self._expirations, (expires_at, next(self._expiration_order), resolved))

    def shutdown(self, *, wait_s: float = 0.2) -> None:
        deadline = monotonic() + max(wait_s, 0)
        with self._condition:
            self._closed = True
            for job in tuple(self._jobs.values()):
                self._cancel_job(job)
            self._condition.notify_all()
        for worker in self._workers:
            if worker is not current_thread():
                worker.join(max(0, deadline - monotonic()))
