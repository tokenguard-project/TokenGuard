"""Fail-closed exact matching for recently orphaned external tool processes."""

from __future__ import annotations

import threading
from collections.abc import Callable, Sequence

import psutil

from src.engine.collection.monitoring.process_identity import ProcessIdentity
from src.engine.modeling.tool_action_identity import (
    ToolActionIdentity,
    process_matches_action,
)

_RECENT_CACHE_SECONDS = 20.0


class PsutilOrphanProcessScanner:
    """Find exact, newly-created action processes without inferring root authority."""

    def __init__(
        self,
        *,
        pid_supplier: Callable[[], Sequence[int]] | None = None,
        process_factory: Callable[[int], psutil.Process] | None = None,
    ) -> None:
        self._pid_supplier = pid_supplier or psutil.pids
        self._process_factory = process_factory or psutil.Process
        self._lock = threading.Lock()
        self._recent: dict[tuple[int, float], ProcessIdentity] = {}
        try:
            self._known_pids = set(self._pid_supplier())
        except Exception:
            self._known_pids = set()

    def scan(
        self,
        action: ToolActionIdentity,
        *,
        created_after: float,
        created_before: float,
    ) -> tuple[ProcessIdentity, ...]:
        if not action.action_identity or created_after > created_before:
            return ()
        with self._lock:
            try:
                current_pids = set(self._pid_supplier())
            except Exception:
                return ()
            new_pids = current_pids - self._known_pids
            self._known_pids = current_pids
            for pid in new_pids:
                try:
                    process = self._process_factory(pid)
                    created_at = process.create_time()
                    if (
                        not isinstance(created_at, (int, float))
                        or created_at <= 0
                        or created_at < created_before - _RECENT_CACHE_SECONDS
                        or created_at > created_before
                    ):
                        continue
                    ppid = process.ppid()
                    argv = process.cmdline()
                except (psutil.AccessDenied, psutil.NoSuchProcess, psutil.ZombieProcess):
                    continue
                if (
                    not isinstance(argv, (list, tuple))
                    or not argv
                ):
                    continue
                identity = ProcessIdentity(
                    pid=pid,
                    create_time=float(created_at),
                    ppid=ppid if isinstance(ppid, int) else None,
                    argv=tuple(str(value) for value in argv),
                )
                self._recent[(identity.pid, identity.create_time)] = identity

            oldest = created_before - _RECENT_CACHE_SECONDS
            self._recent = {
                key: identity
                for key, identity in self._recent.items()
                if identity.create_time >= oldest and identity.pid in current_pids
            }
            return tuple(
                identity
                for identity in self._recent.values()
                if created_after <= identity.create_time <= created_before
                and process_matches_action(list(identity.argv), action)
            )
