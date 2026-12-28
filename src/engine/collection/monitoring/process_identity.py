"""Shared immutable process-identity DTOs for collection and detection layers.

Defines the canonical :class:`ProcessIdentity`, root-binding, and
process-tree-observation types.  Placed in the collection layer so that
``SessionResourceMonitor``, ``LiveActionRegistry``, and guard can share
them without creating reverse dependencies.

See Plan 11 sections 3.3, 5.1, and 5.2 for the locked specification.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Literal

# ---------------------------------------------------------------------------
# Process identity (Plan 11 §3.3)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ProcessCwdReadResult:
    """Privacy-preserving result of an identity-checked process cwd read."""

    resolved: bool
    reason: Literal[
        "ok",
        "process_identity_changed",
        "process_owner_changed",
        "process_cwd_unreadable",
    ]
    cwd: str | None = field(default=None, repr=False)


@dataclass(frozen=True)
class ProcessIdentity:
    """Immutable OS-level identity of a single process.

    ``create_time`` is a POSIX timestamp (seconds since epoch) and is the
    only field guaranteed to be stable across PID reuse — two processes
    with the same *pid* but different *create_time* are different entities.
    """

    pid: int
    create_time: float
    ppid: int | None
    argv: tuple[str, ...]

    def __post_init__(self) -> None:
        # Coerce list → tuple so that no mutable collection leaks.
        if not isinstance(self.argv, tuple):
            object.__setattr__(self, "argv", tuple(self.argv))


# ---------------------------------------------------------------------------
# Root binding (Plan 11 §5.2)
# ---------------------------------------------------------------------------

RootBindingStatus = Literal["bound", "unavailable", "ambiguous"]

RootBindingProvenance = Literal[
    "otel_resource_process_pid",
    "launcher_or_hook_pid",
    "transport_peer_pid",
    "process_scan",
    "none",
]


@dataclass(frozen=True)
class RootCandidate:
    """A single candidate for a session root, with its provenance."""

    identity: ProcessIdentity
    provenance: RootBindingProvenance
    is_shared_app_root: bool = False


@dataclass(frozen=True)
class SessionRootBinding:
    """Resolved root-process binding for one session.

    *can_authorize_kill* is ``True`` only when the provenance is one of the
    three authoritative sources (Plan 11 §5.2 rules 1-3).
    """

    session_id: str
    generation: int
    status: RootBindingStatus
    pid: int | None
    create_time: float | None
    provenance: RootBindingProvenance
    can_authorize_kill: bool
    reason_code: str
    is_shared_app_root: bool = False

    @property
    def is_authoritative(self) -> bool:
        """Shortcut for ``can_authorize_kill and status == "bound"``."""
        return self.can_authorize_kill and self.status == "bound"


# ---------------------------------------------------------------------------
# Process tree observation (Plan 11 §5.1)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ProcessTreeObservation:
    """Snapshot of an entire session process tree at one sampling tick.

    Carries the *root_binding* that was in effect when the sampler thread
    was created, so callbacks never lose provenance.
    """

    session_id: str
    root_binding: SessionRootBinding
    observed_at: datetime
    processes: tuple[ProcessIdentity, ...]
    root_alive: bool

    def __post_init__(self) -> None:
        if not isinstance(self.processes, tuple):
            object.__setattr__(self, "processes", tuple(self.processes))


# ---------------------------------------------------------------------------
# Authority rules (Plan 11 §5.2)
# ---------------------------------------------------------------------------

_AUTHORITATIVE_PROVENANCE: frozenset[RootBindingProvenance] = frozenset({
    "otel_resource_process_pid",
    "launcher_or_hook_pid",
    "transport_peer_pid",
})


def provenance_can_authorize_kill(provenance: RootBindingProvenance) -> bool:
    """Return ``True`` when *provenance* alone is sufficient to authorize OS kill."""
    return provenance in _AUTHORITATIVE_PROVENANCE


# ---------------------------------------------------------------------------
# Construction helpers
# ---------------------------------------------------------------------------


def make_session_root_binding(
    session_id: str,
    generation: int,
    status: RootBindingStatus,
    pid: int | None,
    create_time: float | None,
    provenance: RootBindingProvenance,
    reason_code: str,
    is_shared_app_root: bool = False,
) -> SessionRootBinding:
    """Factory that derives ``can_authorize_kill`` from *provenance*."""
    return SessionRootBinding(
        session_id=session_id,
        generation=generation,
        status=status,
        pid=pid,
        create_time=create_time,
        provenance=provenance,
        can_authorize_kill=provenance_can_authorize_kill(provenance),
        reason_code=reason_code,
        is_shared_app_root=is_shared_app_root,
    )
