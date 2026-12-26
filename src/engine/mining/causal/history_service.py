"""Generation-based scheduler for persisted redundancy analysis."""

from __future__ import annotations

import logging
import os
import threading
import time
from collections import deque
from concurrent.futures import Future
from dataclasses import dataclass, field
from typing import Callable

from sqlalchemy.orm import Session as DBSession

from src.engine.detection.redundancy.client_service import RedundancyClientService
from src.engine.detection.redundancy.semantic_executor import CancellationToken

logger = logging.getLogger(__name__)
_TERMINAL_STATUSES = {"complete", "partial", "failed"}


@dataclass
class _SessionGeneration:
    generation: int = 0
    completed_generation: int = 0
    running: bool = False
    queued: bool = False
    due_at: float = 0.0
    first_pending_at: float = 0.0
    claimed_generation: int = 0
    cancellation_token: CancellationToken | None = None
    waiters: dict[int, Future] = field(default_factory=dict)
    coalesced_submission_count: int = 0
    trailing_pass_count: int = 0


class HistoryAnalysisScheduler:
    """Coalesce submissions while preserving per-session trailing analysis."""

    def __init__(
        self,
        session_factory: Callable[[], DBSession],
        redundancy_service: RedundancyClientService,
        *,
        debounce_seconds: float = 0.5,
        max_debounce_seconds: float = 2.0,
        session_workers: int | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._session_factory = session_factory
        self._redundancy_service = redundancy_service
        self._debounce_seconds = debounce_seconds
        self._max_debounce_seconds = max_debounce_seconds
        self._session_workers = session_workers or int(
            os.environ.get("REDUNDANCY_ANALYSIS_SESSION_WORKERS", "2")
        )
        self._clock = clock
        self._condition = threading.Condition()
        self._states: dict[str, _SessionGeneration] = {}
        self._queue: deque[str] = deque()
        self._completed: dict[str, object] = {}
        self._workers: list[threading.Thread] = []
        self._stopping = False
        self._stopped = False

    def start(self, poll_interval: float | None = None) -> None:
        """Start condition-driven workers; ``poll_interval`` is ignored."""
        del poll_interval
        with self._condition:
            if any(worker.is_alive() for worker in self._workers):
                return
            if self._stopping:
                raise RuntimeError("scheduler is still stopping")
            self._stopped = False
            self._workers = [
                threading.Thread(
                    target=self._run_loop,
                    name=f"redundancy-session-{index}",
                    daemon=True,
                )
                for index in range(self._session_workers)
            ]
            for worker in self._workers:
                worker.start()
        self._recover_interrupted()

    def stop(self, timeout: float = 2.0) -> None:
        with self._condition:
            self._stopping = True
            self._stopped = True
            for state in self._states.values():
                if state.cancellation_token is not None:
                    state.cancellation_token.cancel()
                for future in state.waiters.values():
                    future.cancel()
                state.waiters.clear()
            self._queue.clear()
            self._condition.notify_all()
            workers = list(self._workers)
        deadline = self._clock() + timeout
        for worker in workers:
            worker.join(timeout=max(0.0, deadline - self._clock()))
        with self._condition:
            self._workers = [worker for worker in workers if worker.is_alive()]
            if not self._workers:
                self._stopping = False

    def submit(self, session_id: str) -> int:
        """Record a new input generation and return its generation number."""
        with self._condition:
            self._ensure_accepting()
            state = self._states.setdefault(session_id, _SessionGeneration())
            state.generation += 1
            if state.running or state.queued:
                state.coalesced_submission_count += 1
            if not state.running and not state.queued:
                self._enqueue_pending(session_id, state)
            elif state.queued:
                state.due_at = min(
                    self._clock() + self._debounce_seconds,
                    state.first_pending_at + self._max_debounce_seconds,
                )
            self._condition.notify_all()
            return state.generation

    def submit_many(self, session_ids: list[str]) -> None:
        for session_id in session_ids:
            self.submit(session_id)

    def request(self, session_id: str) -> Future:
        """Join or create the flight that will cover the current manual request."""
        with self._condition:
            self._ensure_accepting()
            state = self._states.setdefault(session_id, _SessionGeneration())
            if state.running and state.generation <= state.claimed_generation:
                state.coalesced_submission_count += 1
                state.generation = state.claimed_generation + 1
            elif not state.running and not state.queued:
                state.generation += 1
                self._enqueue_pending(session_id, state)
            target = state.generation
            future = state.waiters.get(target)
            if future is None:
                future = Future()
                state.waiters[target] = future
            self._condition.notify_all()
            return future

    def _ensure_accepting(self) -> None:
        if self._stopped or self._stopping:
            raise RuntimeError("scheduler_stopped")

    def _enqueue_pending(
        self,
        session_id: str,
        state: _SessionGeneration,
        *,
        immediate: bool = False,
    ) -> None:
        now = self._clock()
        state.queued = True
        state.first_pending_at = now
        state.due_at = now if immediate else now + self._debounce_seconds
        self._queue.append(session_id)

    def _run_loop(self) -> None:
        while True:
            claimed = self._take_ready()
            if claimed is None:
                return
            self._execute(*claimed)

    def _take_ready(
        self,
    ) -> tuple[str, int, CancellationToken, float, dict[str, int]] | None:
        with self._condition:
            while True:
                if self._stopping:
                    return None
                if not self._queue:
                    self._condition.wait()
                    continue
                session_id = self._queue[0]
                state = self._states.get(session_id)
                if state is None or not state.queued or state.running:
                    self._queue.popleft()
                    continue
                remaining = state.due_at - self._clock()
                if remaining > 0:
                    self._condition.wait(timeout=remaining)
                    continue
                self._queue.popleft()
                state.queued = False
                state.running = True
                state.claimed_generation = state.generation
                token = CancellationToken()
                state.cancellation_token = token
                queue_delay_ms = max(
                    0.0, (self._clock() - state.first_pending_at) * 1000
                )
                metrics = {
                    "coalesced_submission_count": state.coalesced_submission_count,
                    "trailing_pass_count": state.trailing_pass_count,
                }
                return (
                    session_id,
                    state.claimed_generation,
                    token,
                    queue_delay_ms,
                    metrics,
                )

    def _execute(
        self,
        session_id: str,
        claimed_generation: int,
        token: CancellationToken,
        queue_delay_ms: float,
        scheduler_metrics: dict[str, int],
    ) -> None:
        db = None
        result = None
        error: Exception | None = None
        covered = False
        try:
            db = self._session_factory()
            claimed_revision = self._source_revision(db, session_id)
            result = self._redundancy_service.analyze_session(
                db,
                session_id,
                cancellation_token=token,
                queue_delay_ms=queue_delay_ms,
                scheduler_metrics=scheduler_metrics,
            )
            covered = self._result_covers_claim(
                db, session_id, result, claimed_revision
            )
        except Exception as exc:
            error = exc
            logger.error(
                "redundancy analysis failed; session_id=%s error_type=%s",
                session_id,
                type(exc).__name__,
            )
        finally:
            if db is not None:
                db.close()
        self._complete(session_id, claimed_generation, result, error, covered)

    def _result_covers_claim(
        self, db, session_id: str, result: object, claimed_revision: int
    ) -> bool:
        status = getattr(getattr(result, "analysis", result), "status", None)
        if status is None and isinstance(result, dict):
            status = result.get("status")
        if status not in _TERMINAL_STATUSES:
            return False
        try:
            from src.engine.platform.storage.models import RedundancyAnalysisRun

            run = db.query(RedundancyAnalysisRun).filter_by(session_id=session_id).one_or_none()
            if run is not None:
                return (
                    status in {"complete", "partial"}
                    and (run.located_revision or 0) >= claimed_revision
                )
        except (AttributeError, TypeError):
            pass
        return status in {"complete", "partial"}

    @staticmethod
    def _source_revision(db, session_id: str) -> int:
        try:
            from src.engine.platform.storage.models import Session

            row = db.get(Session, session_id)
            return int(row.analysis_input_revision or 0) if row is not None else 0
        except (AttributeError, TypeError, ValueError):
            return 0

    def _complete(
        self,
        session_id: str,
        claimed_generation: int,
        result: object,
        error: Exception | None,
        covered: bool,
    ) -> None:
        with self._condition:
            state = self._states.get(session_id)
            if state is None:
                return
            state.running = False
            state.cancellation_token = None
            if error is not None:
                self._completed[session_id] = {"error": str(error)}
                state.completed_generation = max(
                    state.completed_generation, claimed_generation
                )
                self._finish_waiters(state, claimed_generation, error=error)
            elif covered:
                self._completed[session_id] = result
                state.completed_generation = max(
                    state.completed_generation, claimed_generation
                )
                self._finish_waiters(state, claimed_generation, result=result)
            if state.generation > state.completed_generation and not self._stopping:
                state.trailing_pass_count += 1
                self._enqueue_pending(session_id, state, immediate=True)
            elif not state.waiters:
                self._states.pop(session_id, None)
            self._condition.notify_all()

    @staticmethod
    def _finish_waiters(
        state: _SessionGeneration,
        generation: int,
        *,
        result: object = None,
        error: Exception | None = None,
    ) -> None:
        for target, future in list(state.waiters.items()):
            if target > generation:
                continue
            state.waiters.pop(target, None)
            if future.done():
                continue
            if error is not None:
                future.set_exception(error)
            else:
                future.set_result(result)

    def process_sync(self) -> dict[str, object]:
        """Deterministically drain every generation without debounce waits."""
        while True:
            with self._condition:
                if not self._queue:
                    break
                session_id = self._queue.popleft()
                state = self._states.get(session_id)
                if state is None or state.running or not state.queued:
                    continue
                state.queued = False
                state.running = True
                state.claimed_generation = state.generation
                token = CancellationToken()
                state.cancellation_token = token
                metrics = {
                    "coalesced_submission_count": state.coalesced_submission_count,
                    "trailing_pass_count": state.trailing_pass_count,
                }
                claimed = (
                    session_id,
                    state.claimed_generation,
                    token,
                    0.0,
                    metrics,
                )
            self._execute(*claimed)
        with self._condition:
            return dict(self._completed)

    def pending_count(self) -> int:
        with self._condition:
            return sum(1 for state in self._states.values() if state.queued)

    def _recover_interrupted(self) -> None:
        db = None
        try:
            from src.engine.platform.storage.models import (
                RedundancyAnalysisRun,
                Session,
            )

            db = self._session_factory()
            for run in db.query(RedundancyAnalysisRun).filter_by(status="running").all():
                run.status = "failed"
                run.error_code = "ANALYSIS_INTERRUPTED"
                run.error_message = "Analysis interrupted by process restart"
            runs = {
                run.session_id: run
                for run in db.query(RedundancyAnalysisRun).all()
            }
            session_ids = []
            for row in db.query(Session).all():
                located_revision = getattr(
                    runs.get(row.id), "located_revision", 0
                ) or 0
                if (row.analysis_input_revision or 0) > located_revision:
                    session_ids.append(row.id)
            db.commit()
            for session_id in session_ids:
                self.submit(session_id)
        except (AttributeError, TypeError):
            if db is not None and hasattr(db, "rollback"):
                db.rollback()
        finally:
            if db is not None:
                db.close()
