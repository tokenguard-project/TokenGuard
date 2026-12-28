"""Simple in-memory task queue."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass


@dataclass(frozen=True)
class QueuedJob:
    job_id: str
    payload: str
    attempt: int = 0


class JobQueue:
    def __init__(self) -> None:
        self._items: deque[QueuedJob] = deque()

    def push(self, job: QueuedJob) -> None:
        self._items.append(job)

    def pop(self) -> QueuedJob | None:
        return self._items.popleft() if self._items else None

    def __len__(self) -> int:
        return len(self._items)
