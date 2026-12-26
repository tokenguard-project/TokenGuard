from __future__ import annotations

import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Callable, TypeVar

from src.engine.mining.causal.analysis_provider import ProviderCallResult

T = TypeVar("T")


class CancellationToken:
    def __init__(self) -> None:
        self._event = threading.Event()

    def cancel(self) -> None:
        self._event.set()

    @property
    def cancelled(self) -> bool:
        return self._event.is_set()


class SemanticRequestExecutor:
    """Own the process-wide bound for all provider-backed semantic calls."""

    def __init__(self, *, max_workers: int) -> None:
        if max_workers < 1:
            raise ValueError("max_workers must be positive")
        self._executor = ThreadPoolExecutor(
            max_workers=max_workers,
            thread_name_prefix="redundancy-semantic",
        )
        self._lock = threading.Lock()
        self._closed = False
        self._active = 0
        self._peak_active = 0
        self._submitted = 0

    def submit(
        self,
        fn: Callable[[float], T],
        *,
        deadline: float,
        cancellation_token: CancellationToken,
    ) -> Future[T | ProviderCallResult]:
        def guarded() -> T | ProviderCallResult:
            with self._lock:
                self._active += 1
                self._peak_active = max(self._peak_active, self._active)
            try:
                if cancellation_token.cancelled:
                    return ProviderCallResult(None, "cancelled", False)
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return ProviderCallResult(None, "timeout", True)
                return fn(remaining)
            finally:
                with self._lock:
                    self._active -= 1

        with self._lock:
            if self._closed:
                raise RuntimeError("semantic_executor_closed")
            self._submitted += 1
            return self._executor.submit(guarded)

    def diagnostics(self) -> dict[str, int]:
        with self._lock:
            return {
                "active": self._active,
                "peak_active": self._peak_active,
                "submitted": self._submitted,
            }

    def close(self, *, cancel_pending: bool = True, wait: bool = True) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
        self._executor.shutdown(wait=wait, cancel_futures=cancel_pending)
