"""SessionResourceMonitor — continuous OS-level sampling keyed to agent sessions.

Design authority: span→resource binding design doc §三 (same basis as
``otel_resource_binding.bind_otel_span_resources``).

Core idea: when a root OTel span arrives and carries ``process.pid``, we start a
daemon thread that every 250–500 ms re-walks the process sub-tree (root PID +
all recursive children) and persists one ``ResourceSampleRecord`` row per PID per
tick.  When a span's ``[start, end]`` window is later analysed by
``bind_otel_span_resources``, it can load these rows from the DB and correlate
them to the span.

Cmdline storage note
--------------------
``ResourceSampleRecord`` has no ``cmdline`` column (migration is frozen for this
issue).  We cache the first observed ``cmdline`` for each PID in an in-memory
dict on the monitor instance and expose ``get_cmdline(pid)``.  This is a best-
effort cache: it is lost on process restart and not persisted to the DB.
"""

from __future__ import annotations

import logging
import threading
import time
from datetime import datetime, timezone
from typing import Callable, Mapping

from src.engine.collection.monitoring.process_identity import (
    ProcessCwdReadResult,
    ProcessIdentity,
    ProcessTreeObservation,
    RootBindingProvenance,
    RootCandidate,
    SessionRootBinding,
    make_session_root_binding,
    provenance_can_authorize_kill,
)
from src.engine.collection.monitoring.process_sampler import OSAdapter
from src.engine.platform.storage.database import database_write_lock
from src.engine.platform.storage.models import ResourceSampleRecord

_logger = logging.getLogger(__name__)

# Sampling interval: 300 ms is a good compromise between resolution and overhead.
_SAMPLE_INTERVAL_S = 0.3

# Sentinel value used as span_id for session-root samples so they can be
# distinguished from span-specific samples in the resource_samples table.
_SESSION_ROOT_SPAN_TYPE = "session_root"


class SessionResourceMonitor:
    """Manages one background sampling thread per agent session.

    Usage::

        monitor = SessionResourceMonitor(adapter=PsutilAdapter(), session_factory=SessionLocal)
        monitor.ensure_started("sess-abc", root_pid=12345)
        # … later …
        monitor.stop("sess-abc")
        # … or on shutdown …
        monitor.stop_all()

    Parameters:
        adapter: An :class:`~engine.collection.monitoring.process_sampler.OSAdapter`
            for process sampling.  Swap for a fake in tests.
        session_factory: Zero-arg callable that returns a SQLAlchemy ``Session``.
            A *new* session is opened per flush tick to avoid cross-thread
            session sharing.
    """

    def __init__(
        self,
        adapter: OSAdapter,
        session_factory: Callable,
        *,
        observer: Callable[[ProcessTreeObservation], None] | None = None,
    ) -> None:
        self._adapter = adapter
        self._session_factory = session_factory
        self._observer = observer
        self._lock = threading.Lock()
        # session_id → _SamplerThread
        self._threads: dict[str, _SamplerThread] = {}
        # Plan 11 Task 6: structured root binding state
        # session_id → SessionRootBinding
        self._bindings: dict[str, SessionRootBinding] = {}
        self._generations: dict[str, int] = {}
        # (pid, create_time) → session_id  (reverse index for conflict detection)
        self._pid_index: dict[tuple[int, float], str] = {}
        # Shared application roots may be referenced by multiple sessions.
        self._shared_pid_index: dict[tuple[int, float], set[str]] = {}
        # Action targets remain exclusive even when their application root is shared.
        self._action_pid_index: dict[tuple[int, float], tuple[str, str]] = {}
        self._action_key_index: dict[tuple[str, str], tuple[int, float]] = {}
        # pid → first observed cmdline (in-memory cache, not persisted)
        self._cmdline_cache: dict[int, list[str]] = {}
        self._cmdline_lock = threading.Lock()

    # ── Public API ──────────────────────────────────────────────────────────

    # Plan 11 Task 6: bind_root_candidates is the single public entry point
    # for binding session roots.  It performs batch atomic conflict resolution.

    def bind_root_candidates(
        self,
        candidates_by_session: Mapping[str, tuple[RootCandidate, ...]],
    ) -> dict[str, SessionRootBinding]:
        """Atomically bind session roots from a batch of candidates.

        This is the single public entry point for root binding.  All
        candidates are resolved under one lock: dedup, identity verification,
        conflict detection, bidirectional index reservation, binding
        publication, and thread registration.  Threads are started *after*
        the lock is released to prevent callback re-entrancy.

        Returns a mapping of ``session_id → SessionRootBinding`` for every
        session in the input batch.
        """
        results: dict[str, SessionRootBinding] = {}
        threads_to_stop: list[_SamplerThread] = []
        threads_to_start: list[_SamplerThread] = []

        with self._lock:
            affected = set(candidates_by_session)
            preserved: set[str] = set()
            preliminary: dict[str, SessionRootBinding] = {}
            for session_id, candidates in candidates_by_session.items():
                existing = self._live_authoritative_binding_for_scan_only(
                    session_id,
                    candidates,
                )
                if existing is not None:
                    preliminary[session_id] = existing
                    preserved.add(session_id)
                else:
                    preliminary[session_id] = self._resolve_candidate(
                        session_id,
                        candidates,
                    )
            external_claims = {
                identity: owner
                for identity, owner in self._pid_index.items()
                if owner not in affected
            }
            external_shared = {
                identity
                for identity, owners in self._shared_pid_index.items()
                if owners - affected
            }
            claims: dict[tuple[int, float], list[tuple[str, bool]]] = {}
            for session_id, binding in preliminary.items():
                if binding.status == "bound":
                    assert binding.pid is not None and binding.create_time is not None
                    claims.setdefault((binding.pid, binding.create_time), []).append(
                        (session_id, binding.is_shared_app_root)
                    )

            for session_id, binding in preliminary.items():
                if session_id in preserved:
                    results[session_id] = binding
                    continue
                generation = self._generations.get(session_id, 0) + 1
                if binding.status == "bound":
                    identity = (binding.pid, binding.create_time)
                    batch_claims = claims[identity]
                    shared_conflict = (
                        binding.is_shared_app_root
                        and (
                            identity in external_claims
                            or any(not is_shared for _, is_shared in batch_claims)
                        )
                    )
                    exclusive_conflict = (
                        not binding.is_shared_app_root
                        and (
                            identity in external_claims
                            or identity in external_shared
                            or len(batch_claims) > 1
                        )
                    )
                    if shared_conflict or exclusive_conflict:
                        reason_code = (
                            "PID_CLAIMED_BY_OTHER_SESSION"
                            if identity in external_claims or identity in external_shared
                            else "PID_CLAIMED_BY_MULTIPLE_SESSIONS"
                        )
                        binding = make_session_root_binding(
                            session_id=session_id,
                            generation=generation,
                            status="ambiguous",
                            pid=binding.pid,
                            create_time=binding.create_time,
                            provenance="none",
                            reason_code=reason_code,
                        )
                    else:
                        binding = self._with_generation(binding, generation)
                else:
                    binding = self._with_generation(binding, generation)
                results[session_id] = binding
                self._generations[session_id] = generation

            for session_id in affected:
                old = self._bindings.pop(session_id, None)
                if old is not None and old.pid is not None and old.create_time is not None:
                    identity = (old.pid, old.create_time)
                    if old.is_shared_app_root:
                        owners = self._shared_pid_index.get(identity)
                        if owners is not None:
                            owners.discard(session_id)
                            if not owners:
                                self._shared_pid_index.pop(identity, None)
                    elif self._pid_index.get(identity) == session_id:
                        self._pid_index.pop(identity, None)

            for session_id, binding in results.items():
                old_thread = self._threads.get(session_id)
                same_identity = (
                    old_thread is not None
                    and old_thread.root_binding.pid == binding.pid
                    and old_thread.root_binding.create_time == binding.create_time
                    and binding.status == "bound"
                )
                self._bindings[session_id] = binding
                if binding.status != "bound":
                    removed = self._threads.pop(session_id, None)
                    if removed is not None:
                        threads_to_stop.append(removed)
                    continue

                assert binding.pid is not None and binding.create_time is not None
                identity = (binding.pid, binding.create_time)
                if binding.is_shared_app_root:
                    self._shared_pid_index.setdefault(identity, set()).add(session_id)
                else:
                    self._pid_index[identity] = session_id
                if same_identity:
                    old_thread.update_binding(binding)
                    continue
                removed = self._threads.pop(session_id, None)
                if removed is not None:
                    threads_to_stop.append(removed)
                new_thread = self._ensure_started(binding)
                if new_thread is not False:
                    threads_to_start.append(new_thread)

        for thread in threads_to_stop:
            thread.stop()
        for thread in threads_to_start:
            thread.start()

        return results

    def _live_authoritative_binding_for_scan_only(
        self,
        session_id: str,
        candidates: tuple[RootCandidate, ...],
    ) -> SessionRootBinding | None:
        """Keep a verified live root when a later batch contains scans only."""
        if not candidates or any(
            provenance_can_authorize_kill(candidate.provenance)
            for candidate in candidates
        ):
            return None
        existing = self._bindings.get(session_id)
        if (
            existing is None
            or existing.status != "bound"
            or existing.pid is None
            or existing.create_time is None
            or not provenance_can_authorize_kill(existing.provenance)
        ):
            return None
        snapshot = self._adapter.sample_pid(existing.pid)
        if snapshot is None or snapshot.create_time != existing.create_time:
            return None
        return existing

    def resolve_root(self, session_id: str) -> SessionRootBinding:
        """Return the current root binding for *session_id*.

        Returns ``status="unavailable"`` when no binding exists.
        """
        with self._lock:
            binding = self._bindings.get(session_id)
            if binding is not None:
                return binding
        return make_session_root_binding(
            session_id=session_id,
            generation=0,
            status="unavailable",
            pid=None,
            create_time=None,
            provenance="none",
            reason_code="NO_BINDING",
        )

    @staticmethod
    def _with_generation(
        binding: SessionRootBinding, generation: int
    ) -> SessionRootBinding:
        return make_session_root_binding(
            session_id=binding.session_id,
            generation=generation,
            status=binding.status,
            pid=binding.pid,
            create_time=binding.create_time,
            provenance=binding.provenance,
            reason_code=binding.reason_code,
            is_shared_app_root=binding.is_shared_app_root,
        )

    def _resolve_candidate(
        self, session_id: str, candidates: tuple[RootCandidate, ...]
    ) -> SessionRootBinding:
        """Resolve one session without consulting cross-session ownership."""
        if not candidates:
            return make_session_root_binding(
                session_id=session_id, generation=0, status="unavailable",
                pid=None, create_time=None, provenance="none",
                reason_code="NO_CANDIDATES",
            )

        unique: dict[tuple[int, float, RootBindingProvenance], RootCandidate] = {}
        for candidate in candidates:
            identity = candidate.identity
            if identity.pid <= 0 or identity.create_time <= 0:
                continue
            snapshot = self._adapter.sample_pid(identity.pid)
            if snapshot is None or snapshot.create_time != identity.create_time:
                continue
            unique[(identity.pid, identity.create_time, candidate.provenance)] = candidate

        authoritative = [
            candidate for candidate in unique.values()
            if provenance_can_authorize_kill(candidate.provenance)
        ]
        authoritative_identities = {
            (candidate.identity.pid, candidate.identity.create_time)
            for candidate in authoritative
        }
        if len(authoritative_identities) > 1:
            return make_session_root_binding(
                session_id=session_id, generation=0, status="ambiguous",
                pid=None, create_time=None, provenance="none",
                reason_code="MULTIPLE_AUTHORITATIVE",
            )
        elif len(authoritative_identities) == 1:
            priority = {
                "otel_resource_process_pid": 0,
                "launcher_or_hook_pid": 1,
                "transport_peer_pid": 2,
            }
            cand = min(authoritative, key=lambda item: priority[item.provenance])
        else:
            scan_by_identity = {
                (candidate.identity.pid, candidate.identity.create_time): candidate
                for candidate in unique.values()
                if candidate.provenance == "process_scan"
            }
            if len(scan_by_identity) > 1:
                return make_session_root_binding(
                    session_id=session_id, generation=0, status="ambiguous",
                    pid=None, create_time=None, provenance="none",
                    reason_code="MULTIPLE_SCAN_CANDIDATES",
                )
            elif len(scan_by_identity) == 1:
                cand = next(iter(scan_by_identity.values()))
            else:
                return make_session_root_binding(
                    session_id=session_id, generation=0, status="unavailable",
                    pid=None, create_time=None, provenance="none",
                    reason_code="NO_VIABLE_CANDIDATE",
                )

        return make_session_root_binding(
            session_id=session_id, generation=0, status="bound",
            pid=cand.identity.pid, create_time=cand.identity.create_time,
            provenance=cand.provenance, reason_code="OK",
            is_shared_app_root=cand.is_shared_app_root,
        )

    def claim_action_process(
        self,
        session_id: str,
        action_key: str,
        identity: ProcessIdentity,
    ) -> bool:
        """Atomically claim one non-root descendant for a scoped action."""
        with self._lock:
            binding = self._bindings.get(session_id)
            if (
                binding is None
                or binding.status != "bound"
                or binding.pid is None
                or binding.create_time is None
                or identity.pid == binding.pid
            ):
                return False
            snapshot = self._adapter.sample_pid(identity.pid)
            if snapshot is None or snapshot.create_time != identity.create_time:
                return False
            if identity.pid not in self._adapter.children(binding.pid):
                return False

            process_key = (identity.pid, identity.create_time)
            owner = (session_id, action_key)
            current_owner = self._action_pid_index.get(process_key)
            current_process = self._action_key_index.get(owner)
            if current_owner not in {None, owner}:
                return False
            if current_process not in {None, process_key}:
                return False
            self._action_pid_index[process_key] = owner
            self._action_key_index[owner] = process_key
            return True

    def release_action_process(self, session_id: str, action_key: str) -> None:
        """Release one action-scoped child claim, if present."""
        with self._lock:
            owner = (session_id, action_key)
            process_key = self._action_key_index.pop(owner, None)
            if process_key is not None and self._action_pid_index.get(process_key) == owner:
                self._action_pid_index.pop(process_key, None)

    def read_claimed_action_cwd(
        self,
        session_id: str,
        action_key: str,
        identity: ProcessIdentity,
        root_generation: int,
    ) -> ProcessCwdReadResult:
        """Read cwd only while an exact action claim and root remain valid."""
        with self._lock:
            invalid = self._validate_action_cwd_claim_locked(
                session_id,
                action_key,
                identity,
                root_generation,
            )
        if invalid is not None:
            return invalid

        result = self._adapter.read_cwd(identity.pid, identity.create_time)

        with self._lock:
            invalid = self._validate_action_cwd_claim_locked(
                session_id,
                action_key,
                identity,
                root_generation,
            )
        if invalid is not None:
            return invalid
        return result

    def _validate_action_cwd_claim_locked(
        self,
        session_id: str,
        action_key: str,
        identity: ProcessIdentity,
        root_generation: int,
    ) -> ProcessCwdReadResult | None:
        binding = self._bindings.get(session_id)
        if (
            binding is None
            or binding.status != "bound"
            or binding.pid is None
            or binding.create_time is None
            or binding.generation != root_generation
            or identity.pid == binding.pid
        ):
            return ProcessCwdReadResult(False, "process_identity_changed")

        process_key = (identity.pid, identity.create_time)
        owner = (session_id, action_key)
        claimed_process = self._action_key_index.get(owner)
        if claimed_process is None:
            return ProcessCwdReadResult(False, "process_owner_changed")
        if claimed_process != process_key:
            reason = (
                "process_identity_changed"
                if claimed_process[0] == identity.pid
                else "process_owner_changed"
            )
            return ProcessCwdReadResult(False, reason)
        if self._action_pid_index.get(process_key) != owner:
            return ProcessCwdReadResult(False, "process_owner_changed")

        root_snapshot = self._adapter.sample_pid(binding.pid)
        process_snapshot = self._adapter.sample_pid(identity.pid)
        if (
            root_snapshot is None
            or root_snapshot.create_time != binding.create_time
            or process_snapshot is None
            or process_snapshot.create_time != identity.create_time
            or identity.pid not in self._adapter.children(binding.pid)
        ):
            return ProcessCwdReadResult(False, "process_identity_changed")
        return None

    def _release_session_action_claims_locked(self, session_id: str) -> None:
        owners = [
            owner for owner in self._action_key_index
            if owner[0] == session_id
        ]
        for owner in owners:
            process_key = self._action_key_index.pop(owner)
            if self._action_pid_index.get(process_key) == owner:
                self._action_pid_index.pop(process_key, None)

    def _make_thread(
        self, session_id: str, binding: SessionRootBinding
    ) -> "_SamplerThread":
        """Create a new _SamplerThread for the given binding."""
        assert binding.pid is not None
        return _SamplerThread(
            session_id=session_id,
            root_pid=binding.pid,
            adapter=self._adapter,
            session_factory=self._session_factory,
            cmdline_cache=self._cmdline_cache,
            cmdline_lock=self._cmdline_lock,
            on_exit=self._remove_finished_thread,
            observer=self._observer,
            root_binding_override=binding,
        )

    def _ensure_started(
        self, binding: SessionRootBinding
    ) -> "_SamplerThread | bool":
        """Register a sampler only for a binding adjudicated by the batch path."""
        if binding.status != "bound" or binding.pid is None:
            return False
        thread = self._make_thread(binding.session_id, binding)
        self._threads[binding.session_id] = thread
        return thread

    def _remove_finished_thread(self, thread: "_SamplerThread") -> None:
        with self._lock:
            if self._threads.get(thread.session_id) is thread:
                self._threads.pop(thread.session_id, None)
                binding = self._bindings.pop(thread.session_id, None)
            else:
                binding = None
            if binding is not None and binding.pid is not None and binding.create_time is not None:
                key = (thread.root_binding.pid, thread.root_binding.create_time)
                if binding.is_shared_app_root:
                    owners = self._shared_pid_index.get(key)
                    if owners is not None:
                        owners.discard(thread.session_id)
                        if not owners:
                            self._shared_pid_index.pop(key, None)
                elif self._pid_index.get(key) == thread.session_id:
                    self._pid_index.pop(key, None)
                self._release_session_action_claims_locked(thread.session_id)

    def stop(self, session_id: str) -> None:
        """Stop sampling for *session_id*.  No-op if not sampling."""
        with self._lock:
            thread = self._threads.pop(session_id, None)
            # Plan 11 Task 6: release binding and reverse index
            binding = self._bindings.pop(session_id, None)
            if binding is not None and binding.pid is not None and binding.create_time is not None:
                key = (binding.pid, binding.create_time)
                if binding.is_shared_app_root:
                    owners = self._shared_pid_index.get(key)
                    if owners is not None:
                        owners.discard(session_id)
                        if not owners:
                            self._shared_pid_index.pop(key, None)
                elif self._pid_index.get(key) == session_id:
                    self._pid_index.pop(key, None)
                self._release_session_action_claims_locked(session_id)
        if thread is not None:
            thread.stop()
            _logger.debug(
                "SessionResourceMonitor: stopped sampling for session=%s",
                session_id,
            )

    def stop_all(self) -> None:
        """Stop all active sampling threads (called on app shutdown)."""
        with self._lock:
            threads = list(self._threads.values())
            self._threads.clear()
            self._bindings.clear()
            self._pid_index.clear()
            self._shared_pid_index.clear()
            self._action_pid_index.clear()
            self._action_key_index.clear()
        for thread in threads:
            thread.stop()
        _logger.debug(
            "SessionResourceMonitor: stopped all %d sampling threads", len(threads)
        )

    def get_cmdline(self, pid: int) -> list[str]:
        """Return the cached cmdline for *pid*, or ``[]`` if not yet observed."""
        with self._cmdline_lock:
            return list(self._cmdline_cache.get(pid, []))

    def get_root_pid(self, session_id: str) -> int | None:
        """Return the live root PID for *session_id*, or ``None`` if inactive."""
        binding = self.resolve_root(session_id)
        return binding.pid if binding.status == "bound" else None

    # ── Properties (for tests / diagnostics) ────────────────────────────────

    @property
    def active_sessions(self) -> list[str]:
        """Return the session IDs currently being sampled."""
        with self._lock:
            return list(self._threads.keys())


class _SamplerThread:
    """Background thread that samples a process sub-tree for one session."""

    def __init__(
        self,
        *,
        session_id: str,
        root_pid: int,
        adapter: OSAdapter,
        session_factory: Callable,
        cmdline_cache: dict[int, list[str]],
        cmdline_lock: threading.Lock,
        on_exit: Callable[["_SamplerThread"], None] | None = None,
        observer: Callable[[ProcessTreeObservation], None] | None = None,
        root_binding_override: SessionRootBinding | None = None,
    ) -> None:
        self._session_id = session_id
        self._root_pid = root_pid
        self._adapter = adapter
        self._session_factory = session_factory
        self._cmdline_cache = cmdline_cache
        self._cmdline_lock = cmdline_lock
        self._on_exit = on_exit
        self._observer = observer
        self._flush_count = 0
        self._logged_no_records = False
        self._root_dead_emitted = False
        self._stop_event = threading.Event()

        # Plan 11 Task 6: use provided binding or construct default
        if root_binding_override is not None:
            self._root_binding = root_binding_override
        else:
            self._root_binding = make_session_root_binding(
                session_id=session_id,
                generation=1,
                status="bound",
                pid=root_pid,
                create_time=None,
                provenance="process_scan",
                reason_code="OK",
            )
        self._thread = threading.Thread(
            target=self._run,
            daemon=True,
            name=f"session-resource-monitor-{session_id[:12]}",
        )

    @property
    def root_binding(self) -> SessionRootBinding:
        """The immutable root binding for this sampler thread."""
        return self._root_binding

    def update_binding(self, new_binding: SessionRootBinding) -> None:
        """Plan 11 Task 6: atomically upgrade the binding (e.g. process_scan → authoritative)."""
        self._root_binding = new_binding
        self._root_pid = new_binding.pid if new_binding.pid is not None else self._root_pid

    @property
    def root_pid(self) -> int:
        """Return the process root being sampled by this thread."""
        return self._root_pid

    @property
    def session_id(self) -> str:
        return self._session_id

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        self._thread.join(timeout=_SAMPLE_INTERVAL_S * 4)

    def _run(self) -> None:
        root_exited = False
        try:
            while not self._stop_event.is_set():
                try:
                    if not self._tick():
                        root_exited = True
                        break
                except Exception:
                    _logger.warning(
                        "SessionResourceMonitor tick error for session=%s",
                        self._session_id,
                        exc_info=True,
                    )
                self._stop_event.wait(timeout=_SAMPLE_INTERVAL_S)

            # Plan 11 review: only emit root_dead when the root process
            # genuinely exited, NOT when stop() was called explicitly.
            if root_exited and not self._stop_event.is_set():
                self._emit_root_dead()
        finally:
            if self._on_exit is not None:
                self._on_exit(self)

    def _emit_root_dead(self) -> None:
        """Emit a single root_alive=False observation (Plan 11 §5.1)."""
        if self._root_dead_emitted or self._observer is None:
            return
        self._root_dead_emitted = True
        try:
            self._observer(
                ProcessTreeObservation(
                    session_id=self._session_id,
                    root_binding=self._root_binding,
                    observed_at=datetime.now(timezone.utc),
                    processes=(),
                    root_alive=False,
                )
            )
        except Exception:
            _logger.warning(
                "live_action.observer_error session=%s error=%s",
                self._session_id[:12],
                "root_dead_observation_failed",
                exc_info=True,
            )

    def _emit_process_tree(self, snapshots: list) -> None:
        """Build and deliver a ProcessTreeObservation from tick snapshots (Plan 11 §5.1)."""
        if self._observer is None:
            return
        try:
            identities = []
            for pid, snap in snapshots:
                if snap is None:
                    continue
                # Plan 11 review: skip processes with unknown create_time.
                # A create_time of None or 0.0 is not a stable identity.
                if snap.create_time is None or snap.create_time <= 0.0:
                    continue
                argv = tuple(snap.cmdline) if snap.cmdline else ()
                identities.append(
                    ProcessIdentity(
                        pid=pid,
                        create_time=snap.create_time,
                        ppid=snap.ppid,
                        argv=argv,
                    )
                )
            self._observer(
                ProcessTreeObservation(
                    session_id=self._session_id,
                    root_binding=self._root_binding,
                    observed_at=datetime.now(timezone.utc),
                    processes=tuple(identities),
                    root_alive=True,
                )
            )
        except Exception:
            _logger.warning(
                "live_action.observer_error session=%s error=%s",
                self._session_id[:12],
                "process_tree_observation_failed",
                exc_info=True,
            )

    def _tick(self) -> bool:
        """One sampling cycle: re-walk sub-tree, sample each PID, flush to DB."""
        root_snapshot = self._adapter.sample_pid(self._root_pid)
        if root_snapshot is None:
            if not self._logged_no_records:
                self._logged_no_records = True
                _logger.info(
                    "SessionResourceMonitor: root process exited for session=%s pid=%d",
                    self._session_id,
                    self._root_pid,
                )
            return False

        # Re-walk the child tree every tick to capture short-lived subprocesses.
        children = self._adapter.children(self._root_pid)
        snapshots = [(self._root_pid, root_snapshot)]
        snapshots.extend((pid, self._adapter.sample_pid(pid)) for pid in children)

        now = time.time()
        records: list[ResourceSampleRecord] = []

        for pid, snap in snapshots:
            if snap is None:
                continue

            # Update cmdline cache (first-seen wins; subsequent ticks reuse cached value).
            if snap.cmdline is not None:
                with self._cmdline_lock:
                    if pid not in self._cmdline_cache and snap.cmdline:
                        self._cmdline_cache[pid] = snap.cmdline
            else:
                # adapter returned no cmdline in snapshot; try cmdline() directly
                with self._cmdline_lock:
                    if pid not in self._cmdline_cache:
                        cl = self._adapter.cmdline(pid)
                        if cl:
                            self._cmdline_cache[pid] = cl

            records.append(
                ResourceSampleRecord(
                    span_id=self._session_id,  # sentinel: session-root span_id
                    span_type=_SESSION_ROOT_SPAN_TYPE,
                    session_id=self._session_id,
                    ts=now,
                    pid=pid,
                    cpu_percent=snap.cpu_percent,
                    rss_bytes=snap.rss_bytes,
                    thread_count=snap.thread_count,
                    liveness=snap.liveness,
                    read_bytes=snap.read_bytes,
                    write_bytes=snap.write_bytes,
                    rx_packets=snap.rx_packets,
                    tx_packets=snap.tx_packets,
                )
            )

        if not records:
            if not self._logged_no_records:
                self._logged_no_records = True
                _logger.warning(
                    "SessionResourceMonitor: no resource samples for session=%s "
                    "root_pid=%d; process may have exited or be inaccessible",
                    self._session_id,
                    self._root_pid,
                )
            return True

        # Persist in a fresh session to avoid cross-thread SQLAlchemy state.
        db = self._session_factory()
        try:
            with database_write_lock:
                for rec in records:
                    db.add(rec)
                db.commit()
            self._flush_count += 1
            if self._flush_count == 1:
                _logger.info(
                    "SessionResourceMonitor: wrote first resource sample batch "
                    "for session=%s rows=%d pids=%d",
                    self._session_id,
                    len(records),
                    len({rec.pid for rec in records}),
                )
            else:
                _logger.debug(
                    "SessionResourceMonitor: wrote resource sample batch "
                    "for session=%s rows=%d pids=%d",
                    self._session_id,
                    len(records),
                    len({rec.pid for rec in records}),
                )
        except Exception:
            _logger.warning(
                "SessionResourceMonitor: DB flush failed for session=%s",
                self._session_id,
                exc_info=True,
            )
            db.rollback()
        finally:
            db.close()

        # Plan 11: emit process tree observation outside DB transaction and lock
        self._emit_process_tree(snapshots)
        return True
