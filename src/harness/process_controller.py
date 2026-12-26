"""Process controller for cleanup execution (CUR-CONTROL).

Provides a safe abstraction over OS process control: terminate, kill, and
liveness checks.  All real OS interaction goes through a :class:`ProcessControlAdapter`
so tests can use :class:`FakeProcessAdapter` without touching real PIDs.

Architecture:
    ProcessController  →  ProcessControlAdapter (protocol)
        │                       ├── FakeProcessAdapter      (tests)
        │                       └── OsProcessAdapter        (production)
        ▼
    ProcessControlResult
"""

from __future__ import annotations

import os
import time
from collections.abc import Collection
from dataclasses import dataclass, field
from typing import Literal, Mapping, Protocol, runtime_checkable

try:
    import psutil
except ImportError:
    psutil = None  # type: ignore[assignment]


# ---------------------------------------------------------------------------
# Adapter protocol
# ---------------------------------------------------------------------------


@runtime_checkable
class ProcessControlAdapter(Protocol):
    """Protocol for OS-level process control.

    Implementations must be safe to call on any PID — missing or invalid
    PIDs should not raise exceptions.
    """

    def is_alive(self, pid: int) -> bool:
        """Return True if *pid* is currently running."""
        ...

    def create_time(self, pid: int) -> float | None:
        """Return the stable process creation time for *pid*."""
        ...

    def terminate(self, pid: int) -> bool:
        """Send SIGTERM (or platform equivalent) to *pid*."""
        ...

    def kill(self, pid: int) -> bool:
        """Send SIGKILL (or platform equivalent) to *pid*."""
        ...

    def suspend(self, pid: int) -> bool:
        """Send SIGSTOP (or platform equivalent) to *pid*, freezing it."""
        ...

    def resume(self, pid: int) -> bool:
        """Send SIGCONT (or platform equivalent) to *pid*, unfreezing it."""
        ...


# ---------------------------------------------------------------------------
# Result
# ---------------------------------------------------------------------------


@dataclass
class ProcessControlResult:
    """Outcome of a process control operation."""

    status: Literal["executed", "failed", "not_executable"]
    """Overall status of the operation."""

    terminated_pids: list[int] = field(default_factory=list)
    """PIDs that were successfully terminated (SIGTERM)."""

    killed_pids: list[int] = field(default_factory=list)
    """PIDs that required SIGKILL after timeout."""

    suspended_pids: list[int] = field(default_factory=list)
    """PIDs that were successfully suspended (SIGSTOP)."""

    resumed_pids: list[int] = field(default_factory=list)
    """PIDs that were successfully resumed (SIGCONT)."""

    suspended_identities: list[tuple[int, float]] = field(default_factory=list)
    """PID/create_time pairs confirmed unchanged before and after suspend."""

    stale_pids: list[int] = field(default_factory=list)
    """PIDs whose identity differed from the caller's expectation."""

    message: str = ""
    """Human-readable result summary."""


# ---------------------------------------------------------------------------
# Fake adapter (for tests)
# ---------------------------------------------------------------------------


class FakeProcessAdapter:
    """In-memory process adapter for tests — never touches real OS.

    PIDs are tracked in a set.  ``terminate()`` and ``kill()`` remove the
    PID from the alive set and record the call.  ``clear()`` resets all
    state for test isolation.
    """

    def __init__(self) -> None:
        self._alive: set[int] = set()
        self._suspended: set[int] = set()
        self._terminate_calls: list[int] = []
        self._kill_calls: list[int] = []
        self._suspend_calls: list[int] = []
        self._resume_calls: list[int] = []
        self._create_times: dict[int, float] = {}
        self.create_time_sequence: dict[int, list[float | None]] = {}
        self.terminate_result = True
        self.kill_result = True
        self.suspend_result = True
        self.resume_result = True

    # -- Protocol methods ---------------------------------------------------

    def is_alive(self, pid: int) -> bool:
        return pid in self._alive

    def create_time(self, pid: int) -> float | None:
        sequence = self.create_time_sequence.get(pid)
        if sequence:
            return sequence.pop(0)
        return self._create_times.get(pid) if pid in self._alive else None

    def terminate(self, pid: int) -> bool:
        if pid not in self._alive or not self.terminate_result:
            return False
        self._alive.discard(pid)
        self._suspended.discard(pid)
        self._terminate_calls.append(pid)
        return True

    def kill(self, pid: int) -> bool:
        if pid not in self._alive or not self.kill_result:
            return False
        self._alive.discard(pid)
        self._suspended.discard(pid)
        self._kill_calls.append(pid)
        return True

    def suspend(self, pid: int) -> bool:
        self._suspend_calls.append(pid)
        if pid not in self._alive or not self.suspend_result:
            return False
        self._suspended.add(pid)
        return True

    def resume(self, pid: int) -> bool:
        self._resume_calls.append(pid)
        if pid not in self._alive or not self.resume_result:
            return False
        self._suspended.discard(pid)
        return True

    # -- Test helpers -------------------------------------------------------

    def add_alive(
        self,
        *pids: int,
        create_times: Mapping[int, float] | None = None,
    ) -> None:
        """Register *pids* as alive (simulate running processes)."""
        self._alive.update(pids)
        for pid in pids:
            self._create_times[pid] = (
                create_times[pid]
                if create_times is not None and pid in create_times
                else float(pid)
            )

    def list_alive(self) -> list[int]:
        """Return sorted list of alive PIDs."""
        return sorted(self._alive)

    def list_suspended(self) -> list[int]:
        """Return sorted list of currently suspended PIDs."""
        return sorted(self._suspended)

    @property
    def terminate_calls(self) -> list[int]:
        """PIDs passed to ``terminate()`` in call order."""
        return list(self._terminate_calls)

    @property
    def kill_calls(self) -> list[int]:
        """PIDs passed to ``kill()`` in call order."""
        return list(self._kill_calls)

    @property
    def suspend_calls(self) -> list[int]:
        """PIDs passed to ``suspend()`` in call order."""
        return list(self._suspend_calls)

    @property
    def resume_calls(self) -> list[int]:
        """PIDs passed to ``resume()`` in call order."""
        return list(self._resume_calls)

    def clear(self) -> None:
        """Reset all state."""
        self._alive.clear()
        self._suspended.clear()
        self._terminate_calls.clear()
        self._kill_calls.clear()
        self._suspend_calls.clear()
        self._resume_calls.clear()
        self._create_times.clear()
        self.create_time_sequence.clear()


# ---------------------------------------------------------------------------
# OS adapter (production)
# ---------------------------------------------------------------------------


class OsProcessAdapter:
    """Real OS adapter backed by ``psutil`` for production process control.

    Keeps a per-PID ``psutil.Process`` cache, mirroring the pattern used by
    ``PsutilAdapter`` in ``src/engine/collection/monitoring/process_sampler.py``.
    Every method is safe to call on any PID — missing processes, permission
    errors, and a missing ``psutil`` dependency are all swallowed silently
    rather than raised, per the :class:`ProcessControlAdapter` contract.
    """

    def __init__(self) -> None:
        self._proc_cache: dict[int, "psutil.Process"] = {}

    def _get_proc(self, pid: int) -> "psutil.Process | None":
        """Return (possibly cached) ``psutil.Process`` for *pid*.

        Creates and caches the object on first access.  Returns ``None`` if
        psutil is not available, or if the PID does not exist / cannot be
        constructed (e.g. out of range) — never raises.
        """
        if psutil is None:
            return None
        if pid not in self._proc_cache:
            try:
                self._proc_cache[pid] = psutil.Process(pid)
            except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess, ValueError):
                return None
        return self._proc_cache[pid]

    def _evict(self, pid: int) -> None:
        """Remove *pid* from the cache (called when the process is gone)."""
        self._proc_cache.pop(pid, None)

    def is_alive(self, pid: int) -> bool:
        if psutil is None:
            return False
        try:
            process = psutil.Process(pid)
            return (
                psutil.pid_exists(pid)
                and process.is_running()
                and process.status() != psutil.STATUS_ZOMBIE
            )
        except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
            return False
        except Exception:
            return False

    def create_time(self, pid: int) -> float | None:
        if psutil is None:
            return None
        try:
            return float(psutil.Process(pid).create_time())
        except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess, ValueError):
            self._evict(pid)
            return None
        except Exception:
            return None

    def terminate(self, pid: int) -> bool:
        p = self._get_proc(pid)
        if p is None:
            return False
        try:
            p.terminate()
            return True
        except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
            self._evict(pid)
        except Exception:
            pass
        return False

    def kill(self, pid: int) -> bool:
        p = self._get_proc(pid)
        if p is None:
            return False
        try:
            p.kill()
            return True
        except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
            self._evict(pid)
        except Exception:
            pass
        return False

    def suspend(self, pid: int) -> bool:
        p = self._get_proc(pid)
        if p is None:
            return False
        try:
            p.suspend()
            return True
        except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
            self._evict(pid)
        except Exception:
            pass
        return False

    def resume(self, pid: int) -> bool:
        p = self._get_proc(pid)
        if p is None:
            return False
        try:
            p.resume()
            return True
        except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
            self._evict(pid)
        except Exception:
            pass
        return False


# ---------------------------------------------------------------------------
# Controller
# ---------------------------------------------------------------------------


class ProcessController:
    """Safe process-control facade for cleanup execution.

    Wraps a :class:`ProcessControlAdapter` and enforces safety rules:

    - empty PID tree → ``not_executable``.
    - terminate alive PIDs first.
    - after *timeout*, kill still-alive PIDs.
    - never raise for per-PID failure; aggregate failure result.
    - missing PIDs are reported but do not crash.
    """

    def __init__(
        self,
        adapter: ProcessControlAdapter,
        timeout: float = 1.0,
    ) -> None:
        self._adapter = adapter
        self._timeout = timeout

    @property
    def adapter(self) -> ProcessControlAdapter:
        return self._adapter

    # -- Public API ---------------------------------------------------------

    def is_alive(self, pid: int) -> bool:
        """Check if *pid* is alive (delegates to adapter)."""
        return self._adapter.is_alive(pid)

    def terminate_tree(
        self,
        pid_tree: list[int],
        *,
        expected_create_times: Mapping[int, float] | None = None,
        protected_pids: Collection[int] | None = None,
        resume_suspended: bool = False,
    ) -> ProcessControlResult:
        """Terminate every PID in *pid_tree*, escalating to kill after timeout.

        Args:
            pid_tree: Ordered list of PIDs to terminate (root first).
            expected_create_times: Optional identity snapshot used to reject
                reused PIDs before both terminate and kill.
            protected_pids: Additional PIDs that must never receive a signal.
            resume_suspended: Resume a still-alive process after SIGTERM so a
                previously suspended target can handle graceful termination.

        Returns:
            :class:`ProcessControlResult` with per-PID outcome details.
        """
        if not pid_tree:
            return ProcessControlResult(
                status="not_executable",
                message="Empty PID tree — nothing to terminate.",
            )

        explicit_protected = set(protected_pids or ())
        always_protected = {os.getpid(), os.getppid()}
        protected: list[int] = []
        candidates: list[int] = []
        seen: set[int] = set()
        for pid in pid_tree:
            if pid in seen:
                continue
            seen.add(pid)
            if pid <= 0 or pid in explicit_protected or pid in always_protected:
                protected.append(pid)
            else:
                candidates.append(pid)

        if not candidates:
            detail = f"; protected={protected}" if protected else ""
            return ProcessControlResult(
                status="not_executable",
                message=f"No non-protected PIDs to terminate{detail}",
            )

        # Check which non-protected PIDs exist at all.
        missing: list[int] = []
        alive: list[int] = []
        for pid in candidates:
            if self._adapter.is_alive(pid):
                alive.append(pid)
            else:
                missing.append(pid)

        if not alive:
            parts = [f"No running non-protected PIDs found: {missing}"]
            if protected:
                parts.append(f"protected={protected}")
            return ProcessControlResult(
                status="not_executable",
                message="; ".join(parts),
            )

        # Phase 1: verify identities, then terminate alive PIDs.
        terminated: list[int] = []
        resumed: list[int] = []
        stale: list[int] = []
        verified_create_times: dict[int, float | None] = {}
        eligible: list[int] = []
        for pid in alive:
            before = self._adapter.create_time(pid)
            if expected_create_times is not None:
                expected = expected_create_times.get(pid)
                if before is None or expected is None or before != expected:
                    stale.append(pid)
                    continue
                verified_create_times[pid] = expected
            else:
                verified_create_times[pid] = before
            eligible.append(pid)
            try:
                if self._adapter.terminate(pid):
                    terminated.append(pid)
                    if resume_suspended and self._adapter.is_alive(pid):
                        verified = verified_create_times[pid]
                        current = self._adapter.create_time(pid)
                        if verified is not None and current != verified:
                            if pid not in stale:
                                stale.append(pid)
                            continue
                        if self._adapter.resume(pid):
                            resumed.append(pid)
            except Exception:
                pass  # per-PID failure is aggregated

        # Phase 2: wait for processes to exit, then kill survivors
        deadline = time.monotonic() + self._timeout
        killed: list[int] = []
        while time.monotonic() < deadline:
            survivors = [
                pid
                for pid in eligible
                if pid not in stale and self._adapter.is_alive(pid)
            ]
            if not survivors:
                break
            time.sleep(0.01)
        else:
            # Timeout reached — kill survivors
            for pid in eligible:
                if pid in stale or not self._adapter.is_alive(pid):
                    continue
                verified = verified_create_times[pid]
                if verified is not None:
                    current = self._adapter.create_time(pid)
                    if current != verified:
                        if pid not in stale:
                            stale.append(pid)
                        continue
                try:
                    if self._adapter.kill(pid):
                        killed.append(pid)
                except Exception:
                    pass

        # Build message and determine status
        parts: list[str] = []
        if terminated:
            parts.append(f"terminated={terminated}")
        if killed:
            parts.append(f"killed={killed}")
        if missing:
            parts.append(f"missing={missing}")
        if stale:
            parts.append(f"stale={stale}")
        if protected:
            parts.append(f"protected={protected}")
        message = "; ".join(parts) if parts else "no action taken"

        # If nothing was actually executed (all failed), report as failed
        if not terminated and not killed:
            return ProcessControlResult(
                status="failed",
                terminated_pids=terminated,
                killed_pids=killed,
                resumed_pids=resumed,
                stale_pids=stale,
                message=message or "All terminate/kill operations failed — no action taken.",
            )

        return ProcessControlResult(
            status="executed",
            terminated_pids=terminated,
            killed_pids=killed,
            resumed_pids=resumed,
            stale_pids=stale,
            message=message,
        )

    def suspend_tree(
        self,
        pid_tree: list[int],
        *,
        expected_create_times: Mapping[int, float] | None = None,
    ) -> ProcessControlResult:
        """Suspend every PID in *pid_tree*, freezing leaves first.

        Suspension order is bottom-up: since *pid_tree* is conventionally
        root-first, PIDs are suspended in reverse order so leaf/descendant
        processes are frozen before their ancestors — this prevents a parent
        that is still running from forking new children while its existing
        descendants are being frozen.

        Args:
            pid_tree: Ordered list of PIDs to suspend (root first).

        Returns:
            :class:`ProcessControlResult` with ``suspended_pids`` populated.
        """
        if not pid_tree:
            return ProcessControlResult(
                status="not_executable",
                message="Empty PID tree — nothing to suspend.",
            )

        missing = [p for p in pid_tree if not self._adapter.is_alive(p)]
        alive = [p for p in pid_tree if self._adapter.is_alive(p)]

        if not alive and missing:
            return ProcessControlResult(
                status="not_executable",
                message=f"No running PIDs found: {missing}",
            )

        suspended: list[int] = []
        suspended_identities: list[tuple[int, float]] = []
        stale: list[int] = []
        for pid in reversed(alive):
            before = self._adapter.create_time(pid)
            expected = (
                expected_create_times.get(pid)
                if expected_create_times is not None
                else before
            )
            if before is None or expected is None or before != expected:
                stale.append(pid)
                continue
            try:
                if not self._adapter.suspend(pid):
                    continue
                after = self._adapter.create_time(pid)
                if after != expected:
                    self._adapter.resume(pid)
                    stale.append(pid)
                    continue
                suspended.append(pid)
                suspended_identities.append((pid, expected))
            except Exception:
                pass  # per-PID failure is aggregated

        parts: list[str] = []
        if suspended:
            parts.append(f"suspended={suspended}")
        if missing:
            parts.append(f"missing={missing}")
        message = "; ".join(parts) if parts else "no action taken"

        if not suspended:
            return ProcessControlResult(
                status="failed",
                suspended_pids=suspended,
                suspended_identities=suspended_identities,
                stale_pids=stale,
                message=message or "All suspend operations failed — no action taken.",
            )

        return ProcessControlResult(
            status="executed",
            suspended_pids=suspended,
            suspended_identities=suspended_identities,
            stale_pids=stale,
            message=message,
        )

    def resume_tree(
        self,
        pid_tree: list[int],
        *,
        expected_create_times: Mapping[int, float] | None = None,
    ) -> ProcessControlResult:
        """Resume every PID in *pid_tree*, unfreezing ancestors first.

        Resume order is top-down (list order as given, conventionally root
        first) — the mirror image of :meth:`suspend_tree`.

        Args:
            pid_tree: Ordered list of PIDs to resume (root first).

        Returns:
            :class:`ProcessControlResult` with ``resumed_pids`` populated.
        """
        if not pid_tree:
            return ProcessControlResult(
                status="not_executable",
                message="Empty PID tree — nothing to resume.",
            )

        missing = [p for p in pid_tree if not self._adapter.is_alive(p)]
        alive = [p for p in pid_tree if self._adapter.is_alive(p)]

        if not alive and missing:
            return ProcessControlResult(
                status="not_executable",
                message=f"No running PIDs found: {missing}",
            )

        resumed: list[int] = []
        stale: list[int] = []
        for pid in alive:
            if expected_create_times is not None:
                expected = expected_create_times.get(pid)
                current = self._adapter.create_time(pid)
                if expected is None or current != expected:
                    stale.append(pid)
                    continue
            try:
                if self._adapter.resume(pid):
                    resumed.append(pid)
            except Exception:
                pass  # per-PID failure is aggregated

        parts: list[str] = []
        if resumed:
            parts.append(f"resumed={resumed}")
        if missing:
            parts.append(f"missing={missing}")
        message = "; ".join(parts) if parts else "no action taken"

        if not resumed:
            return ProcessControlResult(
                status="failed",
                resumed_pids=resumed,
                stale_pids=stale,
                message=message or "All resume operations failed — no action taken.",
            )

        return ProcessControlResult(
            status="executed",
            resumed_pids=resumed,
            stale_pids=stale,
            message=message,
        )
