"""LiveActionRegistry — thread-safe in-memory join of OTel tool events and
process tree observations.

Design authority: Plan 11 §4.

The registry associates accepted ``tool_decision`` events with live OS
process subtrees observed by ``SessionResourceMonitor``.  It does NOT
freeze, kill, or touch the database — it only maintains the in-memory
state needed for ``resolve_finding()`` to answer "is this historical
Finding still running as a killable process right now?"

See Plan 11 §4.4 for the state-transition table.
"""

from __future__ import annotations

import logging
import threading
from collections import OrderedDict
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from typing import Callable, Literal

from src.engine.collection.monitoring.orphan_process_scanner import (
    PsutilOrphanProcessScanner,
)
from src.engine.collection.monitoring.process_identity import (
    ProcessIdentity,
    ProcessTreeObservation,
    RootBindingProvenance,
    SessionRootBinding,
)
from src.engine.modeling.tool_action_identity import (
    ExecutionMode,
    ToolActionIdentity,
    process_matches_action,
)

_logger = logging.getLogger(__name__)

_LEGACY_WRAPPER_PREFIX = (
    "[Console]::OutputEncoding=[System.Text.Encoding]::UTF8; "
)


def normalize_legacy_process_argv(argv: list[str]) -> list[str]:
    """Strip the retired direct agent's frozen Windows output-encoding wrapper.

    Applies only to historic ``tw:action:`` identity matching; active Hermes
    actions never carry the wrapper.
    """
    normalized = list(argv)
    if not normalized:
        return normalized
    executable = normalized[0].replace("\\", "/").rsplit("/", 1)[-1].lower()
    if executable not in {"powershell", "powershell.exe", "pwsh", "pwsh.exe"}:
        return normalized
    for index in range(len(normalized) - 1):
        if normalized[index].lower() in {"-command", "-c"}:
            script = normalized[index + 1]
            if script.startswith(_LEGACY_WRAPPER_PREFIX):
                normalized[index + 1] = script[len(_LEGACY_WRAPPER_PREFIX):]
            break
    return normalized

# ---------------------------------------------------------------------------
# State model (Plan 11 §4.2)
# ---------------------------------------------------------------------------

LiveActionState = Literal[
    "awaiting_process",
    "running_external",
    "in_process",
    "remote",
    "ambiguous",
    "finished",
    "expired",
    "rejected",
]

ToolEventKind = Literal["decision", "result"]


@dataclass(frozen=True)
class LiveActionRecord:
    """Immutable snapshot of one tool action tracked by the registry."""

    session_id: str
    tool_use_id: str
    tool_name: str
    execution_mode: ExecutionMode
    action_command: str | None
    action_identity: str | None
    state: LiveActionState
    process_refs: tuple[ProcessIdentity, ...]
    decision_event_at: datetime
    received_at: datetime
    last_observed_at: datetime | None
    result_success: bool | None = None


@dataclass(frozen=True)
class NormalizedToolEvent:
    """A tool_decision or tool_result event, normalized for registry ingestion."""

    kind: ToolEventKind
    session_id: str
    tool_use_id: str
    event_sequence: int | None
    event_at: datetime
    received_at: datetime
    tool_action: ToolActionIdentity
    decision: Literal["accept", "reject"] | None
    success: bool | None

    @property
    def dedup_key(self) -> tuple[str, str, str, int]:
        """Stable key for idempotent deduplication."""
        seq = self.event_sequence or 0
        return (self.session_id, self.tool_use_id, self.kind, seq)


@dataclass(frozen=True)
class FindingLiveSelector:
    """Query shape for resolving a historical Finding against the registry."""

    finding_id: str
    node_id: str
    category: str
    decided_by: str
    tool_name: str | None
    action_identity: str | None
    tool_use_id: str | None = None


@dataclass(frozen=True)
class LiveStructuralRepetition:
    """A running external action with a prior failed identical action."""

    session_id: str
    tool_use_id: str
    prior_tool_use_id: str
    tool_name: str
    action_command: str
    action_identity: str
    observed_at: datetime
    decided_at: datetime | None = None


@dataclass(frozen=True)
class LiveActionTarget:
    """A verified live external process subtree that can be previewed/killed."""

    finding_id: str
    node_id: str
    session_id: str
    tool_use_id: str
    action_identity: str
    root: ProcessIdentity
    root_generation: int
    root_provenance: RootBindingProvenance
    anchor: ProcessIdentity
    subtree: tuple[ProcessIdentity, ...]
    observed_at: datetime


# ---------------------------------------------------------------------------
# Resolution result (Plan 11 §4.3)
# ---------------------------------------------------------------------------

LiveResolutionStatus = Literal[
    "running_external",
    "not_running",
    "constrain_only",
    "unavailable",
    "ambiguous",
]


@dataclass(frozen=True)
class LiveResolution:
    status: LiveResolutionStatus
    reason_code: str
    process_count: int
    observed_at: datetime | None
    target: LiveActionTarget | None


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_PENDING_TTL_S = 10.0        # awaiting_process → expired
_TOMBSTONE_TTL_S = 30.0      # finished tombstone retention
_ANCHOR_GRACE_TICKS = 4       # anchor disappearance grace (×300ms = 1.2s)
_MAX_PER_SESSION = 256
_MAX_TOTAL = 4096
_EXTERNAL_TOOL_ALLOWLIST = frozenset({"Bash", "WorkspaceBash"})


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------


class LiveActionRegistry:
    """Thread-safe in-memory join of OTel tool events and process observations.

    Constructor-injected clocks make the registry fully deterministic in tests.
    """

    def __init__(
        self,
        *,
        wall_clock: Callable[[], datetime] | None = None,
        monotonic_clock: Callable[[], float] | None = None,
        orphan_process_scanner: PsutilOrphanProcessScanner | None = None,
    ) -> None:
        self._lock = threading.RLock()
        # tool_use_id → LiveActionRecord  (per-session namespacing via record.session_id)
        self._actions: dict[str, dict[str, LiveActionRecord]] = {}
        # recent (unmatched) process observations for reverse-lookup
        self._pending_observations: OrderedDict[str, ProcessTreeObservation] = OrderedDict()
        # tombstone tracking
        self._tombstones: dict[tuple[str, str], float] = {}
        self._created_mono: dict[tuple[str, str], float] = {}
        self._missing_ticks: dict[tuple[str, str], int] = {}
        # root bindings
        self._roots: dict[str, SessionRootBinding] = {}
        # clocks
        import time as _time
        self._wall = wall_clock or (lambda: datetime.now(timezone.utc))
        self._mono = monotonic_clock or _time.monotonic
        self._orphan_process_scanner = orphan_process_scanner
        self._claim_action_process: Callable[
            [str, str, ProcessIdentity], bool
        ] | None = None
        self._release_action_process: Callable[[str, str], None] | None = None
        # dedup tracking: (session_id, tool_use_id, kind, seq) → True
        self._seen_events: dict[tuple[str, str, str, int], bool] = {}

    # ── Public API (Plan 11 §4.3) ──────────────────────────────────────────

    def set_action_process_owner(
        self,
        *,
        claim: Callable[[str, str, ProcessIdentity], bool],
        release: Callable[[str, str], None],
    ) -> None:
        """Install shared-root child ownership callbacks from the monitor."""
        with self._lock:
            self._claim_action_process = claim
            self._release_action_process = release

    def observe_tool_event(self, event: NormalizedToolEvent) -> None:
        """Ingest a normalized tool_decision or tool_result event."""
        with self._lock:
            self._sweep()
            if not event.session_id or not event.tool_use_id:
                return
            existing = self._actions.get(event.session_id, {}).get(event.tool_use_id)
            can_backfill_result = (
                event.kind == "result"
                and event.success is not None
                and existing is not None
                and existing.state == "finished"
                and existing.result_success is None
            )
            if (
                event.kind == "decision"
                and existing is not None
                and event.decision != "reject"
            ) or (
                event.kind == "result"
                and existing is not None
                and existing.state in ("finished", "expired", "rejected", "ambiguous")
                and not can_backfill_result
            ):
                return
            key = event.dedup_key
            if key in self._seen_events and not can_backfill_result:
                return  # idempotent
            self._seen_events[key] = True

            if event.kind == "decision":
                self._handle_decision(event)
            else:
                self._handle_result(event)

            protected = (
                (event.session_id, event.tool_use_id)
                if event.kind == "decision"
                else None
            )
            self._evict_if_needed(protected)

    def observe_root_binding(self, binding: SessionRootBinding) -> None:
        """Record a resolved session root binding."""
        with self._lock:
            self._sweep()
            existing = self._roots.get(binding.session_id)
            if existing is not None and existing.generation >= binding.generation:
                return  # ignore stale
            if existing is not None and (
                existing.status != "bound"
                or binding.status != "bound"
                or existing.pid != binding.pid
                or existing.create_time != binding.create_time
            ):
                self._close_session(binding.session_id)
            self._roots[binding.session_id] = binding

    def observe_process_tree(self, observation: ProcessTreeObservation) -> None:
        """Ingest a process tree observation from the monitor."""
        with self._lock:
            self._sweep()
            root_binding = self._roots.get(observation.session_id)
            if root_binding is None:
                return
            if observation.root_binding != root_binding:
                return  # stale observation from an old or superseded root

            if not observation.root_alive:
                self._close_session(observation.session_id)
                return

            observation = self._with_orphan_candidates(observation, root_binding)
            self._pending_observations[observation.session_id] = observation
            self._pending_observations.move_to_end(observation.session_id)
            while len(self._pending_observations) > _MAX_TOTAL:
                self._pending_observations.popitem(last=False)
            self._try_match_processes(observation)

    def list_live_structural_repetitions(
        self, session_id: str
    ) -> tuple[LiveStructuralRepetition, ...]:
        """Return only live Bash actions repeated after a failed identical action.

        This is a detection hint, not a kill authorization.  The client still
        requires authoritative root provenance and exact process identity.
        """
        with self._lock:
            self._sweep()
            session = self._actions.get(session_id, {})
            finished = [
                record for record in session.values()
                if record.state == "finished"
                and record.result_success is False
                and record.action_identity
                and record.tool_name in _EXTERNAL_TOOL_ALLOWLIST
            ]
            candidates: list[LiveStructuralRepetition] = []
            for record in session.values():
                if (
                    record.state != "running_external"
                    or not record.action_identity
                    or not record.action_command
                    or record.tool_name not in _EXTERNAL_TOOL_ALLOWLIST
                ):
                    continue
                prior = next(
                    (
                        item for item in finished
                        if item.action_identity == record.action_identity
                        and item.decision_event_at <= record.decision_event_at
                    ),
                    None,
                )
                if prior is None or record.last_observed_at is None:
                    continue
                candidates.append(
                    LiveStructuralRepetition(
                        session_id=session_id,
                        tool_use_id=record.tool_use_id,
                        prior_tool_use_id=prior.tool_use_id,
                        tool_name=record.tool_name,
                        action_command=record.action_command,
                        action_identity=record.action_identity,
                        observed_at=record.last_observed_at,
                        decided_at=record.decision_event_at,
                    )
                )
            return tuple(sorted(candidates, key=lambda item: item.tool_use_id))

    def resolve_finding(self, selector: FindingLiveSelector) -> LiveResolution:
        """Resolve a historical Finding against current live state (Plan 11 §4.5)."""
        with self._lock:
            self._sweep()
            # 1. A historic ``tw:action:`` identity is read-only: it can
            # never authorize a kill, a cwd read or a process fallback, no
            # matter its category. Active OTel/Claude/Hermes behavior is
            # unchanged.
            if selector.tool_use_id and selector.tool_use_id.startswith(
                "tw:action:"
            ):
                return LiveResolution(
                    status="unavailable",
                    reason_code="LEGACY_DIRECT_ACTION_READ_ONLY",
                    process_count=0,
                    observed_at=None,
                    target=None,
                )
            if selector.decided_by != "structural":
                return LiveResolution(
                    status="constrain_only",
                    reason_code="FINDING_NOT_ONLINE_ELIGIBLE",
                    process_count=0, observed_at=None, target=None,
                )

            # 2. Tool classification gate
            in_process_tools = {"Edit", "Glob", "Read", "Write", "NotebookEdit", "Grep"}
            if selector.tool_name in in_process_tools:
                return LiveResolution(
                    status="constrain_only",
                    reason_code="IN_PROCESS_TOOL",
                    process_count=0, observed_at=None, target=None,
                )
            remote_tools = {"llm_request", "model_call", "api_request"}
            if selector.tool_name in remote_tools:
                return LiveResolution(
                    status="constrain_only",
                    reason_code="REMOTE_REQUEST",
                    process_count=0, observed_at=None, target=None,
                )

            # 3. Action identity gate
            if not selector.action_identity:
                return LiveResolution(
                    status="unavailable",
                    reason_code="ACTION_IDENTITY_MISSING",
                    process_count=0, observed_at=None, target=None,
                )

            # 4. Root binding gate
            # Find the session that contains this action_identity
            matches: list[tuple[str, LiveActionRecord]] = []
            saw_ambiguous = False
            for sid, session in self._actions.items():
                for record in session.values():
                    if (
                        record.action_identity == selector.action_identity
                        and (
                            selector.tool_use_id is None
                            or record.tool_use_id == selector.tool_use_id
                        )
                    ):
                        if record.state == "running_external":
                            matches.append((sid, record))
                        elif record.state in ("ambiguous",):
                            saw_ambiguous = True

            if saw_ambiguous or len(matches) > 1:
                return LiveResolution(
                    status="ambiguous",
                    reason_code="PROCESS_MATCH_AMBIGUOUS",
                    process_count=0,
                    observed_at=None,
                    target=None,
                )

            if not matches:
                return LiveResolution(
                    status="not_running",
                    reason_code="PROCESS_EXITED",
                    process_count=0, observed_at=None, target=None,
                )
            matched_session_id, matched_record = matches[0]

            # 5. Root authorization gate
            root = self._roots.get(matched_session_id)
            if root is None or root.status != "bound" or not root.can_authorize_kill:
                if root is not None and root.status == "ambiguous":
                    reason = "ROOT_PID_AMBIGUOUS"
                elif root is not None and root.status == "bound":
                    reason = "ROOT_PID_UNTRUSTED"
                else:
                    reason = "ROOT_PID_UNAVAILABLE"
                return LiveResolution(
                    status="unavailable",
                    reason_code=reason,
                    process_count=0, observed_at=None, target=None,
                )

            # 6. Build target
            target = self._build_target(
                finding_id=selector.finding_id,
                node_id=selector.node_id,
                session_id=matched_session_id,
                record=matched_record,
                root=root,
            )
            if target is None:
                return LiveResolution(
                    status="not_running",
                    reason_code="PROCESS_EXITED",
                    process_count=0,
                    observed_at=matched_record.last_observed_at,
                    target=None,
                )

            return LiveResolution(
                status="running_external",
                reason_code="LIVE_PROCESS_MATCH",
                process_count=len(target.subtree),
                observed_at=target.observed_at,
                target=target,
            )

    def close_session(self, session_id: str) -> None:
        with self._lock:
            self._close_session(session_id)

    def clear(self) -> None:
        with self._lock:
            for session_id, session in self._actions.items():
                for tool_use_id, record in session.items():
                    if record.state == "running_external":
                        self._release_claim(session_id, tool_use_id)
            self._actions.clear()
            self._pending_observations.clear()
            self._tombstones.clear()
            self._roots.clear()
            self._seen_events.clear()
            self._created_mono.clear()
            self._missing_ticks.clear()

    # ── Internal: event handling ───────────────────────────────────────────

    def _handle_decision(self, event: NormalizedToolEvent) -> None:
        now = self._wall()
        key = (event.session_id, event.tool_use_id)
        existing = self._actions.get(event.session_id, {}).get(event.tool_use_id)
        if existing is not None and event.decision != "reject":
            return
        state = self._initial_state(event)
        if key in self._tombstones:
            state = "finished"
        record = LiveActionRecord(
            session_id=event.session_id,
            tool_use_id=event.tool_use_id,
            tool_name=event.tool_action.tool_name,
            execution_mode=event.tool_action.execution_mode,
            action_command=event.tool_action.command,
            action_identity=event.tool_action.action_identity,
            state=state,
            process_refs=(),
            decision_event_at=event.event_at,
            received_at=now,
            last_observed_at=None,
        )
        self._actions.setdefault(event.session_id, {})[event.tool_use_id] = record
        self._created_mono.setdefault(key, self._mono())
        if state in ("finished", "rejected"):
            self._mark_tombstone(key)
        _logger.info(
            "live_action.decision_accepted session=%s tool_use=%s state=%s",
            event.session_id[:12], event.tool_use_id[:12], record.state,
        )
        pending = self._pending_observations.get(event.session_id)
        if pending is not None and record.state == "awaiting_process":
            self._try_match_processes(pending)

    def _handle_result(self, event: NormalizedToolEvent) -> None:
        session = self._actions.get(event.session_id, {})
        record = session.get(event.tool_use_id)
        if record is None:
            self._mark_tombstone((event.session_id, event.tool_use_id))
            return
        if record.state == "finished":
            if record.result_success is None and event.success is not None:
                session[event.tool_use_id] = replace(
                    record,
                    result_success=event.success,
                )
                self._mark_tombstone((event.session_id, event.tool_use_id))
                _logger.info(
                    "live_action.result_backfilled session=%s tool_use=%s success=%s",
                    event.session_id[:12],
                    event.tool_use_id[:12],
                    event.success,
                )
            return  # terminal — idempotent once result_success is known
        if record.state in ("expired", "rejected", "ambiguous"):
            return  # terminal — idempotent
        new_record = replace(record, state="finished", result_success=event.success)
        session[event.tool_use_id] = new_record
        self._release_claim(record.session_id, record.tool_use_id)
        self._mark_tombstone((event.session_id, event.tool_use_id))
        _logger.info(
            "live_action.process_finished session=%s tool_use=%s",
            event.session_id[:12], event.tool_use_id[:12],
        )

    @staticmethod
    def _initial_state(event: NormalizedToolEvent) -> LiveActionState:
        if event.decision != "accept":
            return "rejected"
        mode = event.tool_action.execution_mode
        if mode == "external" and event.tool_action.tool_name in _EXTERNAL_TOOL_ALLOWLIST:
            return "awaiting_process" if event.tool_action.action_identity else "rejected"
        if mode == "in_process":
            return "in_process"
        if mode == "remote":
            return "remote"
        return "rejected"

    # ── Internal: process matching (Plan 11 §4.5) ──────────────────────────

    def _with_orphan_candidates(
        self,
        observation: ProcessTreeObservation,
        root: SessionRootBinding,
    ) -> ProcessTreeObservation:
        scanner = self._orphan_process_scanner
        session = self._actions.get(observation.session_id, {})
        if scanner is None or not root.is_authoritative or not session:
            return observation

        processes = list(observation.processes)
        identities = {(process.pid, process.create_time) for process in processes}
        for record in session.values():
            if (
                record.state not in ("awaiting_process", "running_external")
                or not record.action_identity
                or self._matching_processes(record, observation)
            ):
                continue
            action = ToolActionIdentity(
                tool_name=record.tool_name,
                execution_mode="external",
                command=record.action_command,
                action_identity=record.action_identity,
            )
            try:
                candidates = scanner.scan(
                    action,
                    created_after=record.decision_event_at.timestamp() - 0.5,
                    created_before=record.received_at.timestamp() + 10.0,
                )
            except Exception:
                _logger.warning(
                    "live_action.orphan_scan_failed session=%s tool_use=%s",
                    record.session_id[:12],
                    record.tool_use_id[:12],
                    exc_info=True,
                )
                continue
            for candidate in candidates:
                identity = (candidate.pid, candidate.create_time)
                if identity not in identities:
                    identities.add(identity)
                    processes.append(candidate)
        if len(processes) == len(observation.processes):
            return observation
        return ProcessTreeObservation(
            session_id=observation.session_id,
            root_binding=observation.root_binding,
            observed_at=observation.observed_at,
            processes=tuple(processes),
            root_alive=observation.root_alive,
        )

    def _try_match_processes(self, observation: ProcessTreeObservation) -> None:
        """Match pending external actions to observed processes.

        For each ``awaiting_process`` action in the same session, try to find
        a unique process whose command identity matches the action's identity.
        On a unique match, transition to ``running_external`` with the anchor
        and its descendants as the subtree.  Multiple matches → ``ambiguous``.
        """
        session = self._actions.get(observation.session_id, {})
        if not session:
            return
        by_pid = {process.pid: process for process in observation.processes}

        for tool_use_id, record in list(session.items()):
            if record.state != "running_external" or not record.process_refs:
                continue
            key = (observation.session_id, tool_use_id)
            anchor = record.process_refs[0]
            current = by_pid.get(anchor.pid)
            if current is not None and current.create_time != anchor.create_time:
                self._finish_record(session, tool_use_id, record, "pid_reused")
                continue
            if current is None:
                misses = self._missing_ticks.get(key, 0) + 1
                self._missing_ticks[key] = misses
                if misses >= _ANCHOR_GRACE_TICKS:
                    self._finish_record(session, tool_use_id, record, "anchor_missing")
                continue
            self._missing_ticks[key] = 0
            matching = self._collapse_process_chain(
                self._matching_processes(record, observation),
                observation,
            )
            if len(matching) > 1:
                self._make_ambiguous(session, tool_use_id, record, observation)
                continue
            subtree = self._collect_subtree(current, observation.processes)
            session[tool_use_id] = replace(
                record,
                process_refs=subtree,
                last_observed_at=observation.observed_at,
            )

        for tool_use_id, record in list(session.items()):
            if record.state != "awaiting_process" or not record.action_identity:
                continue
            matching = self._collapse_process_chain(
                self._matching_processes(record, observation),
                observation,
            )
            claimed = {
                (
                    active.process_refs[0].pid,
                    active.process_refs[0].create_time,
                )
                for other_id, active in session.items()
                if other_id != tool_use_id
                and active.state == "running_external"
                and active.process_refs
            }
            if len(matching) == 1 and (
                matching[0].pid,
                matching[0].create_time,
            ) in claimed:
                self._make_ambiguous(session, tool_use_id, record, observation)
                continue
            if len(matching) == 1:
                anchor = matching[0]
                root = self._roots.get(observation.session_id)
                if (
                    root is not None
                    and root.is_shared_app_root
                    and not self._claim_shared_action(
                        observation.session_id,
                        tool_use_id,
                        anchor,
                    )
                ):
                    self._make_ambiguous(
                        session,
                        tool_use_id,
                        record,
                        observation,
                    )
                    continue
                subtree = self._collect_subtree(anchor, observation.processes)
                session[tool_use_id] = replace(
                    record,
                    state="running_external",
                    process_refs=subtree,
                    last_observed_at=observation.observed_at,
                )
                self._missing_ticks[(observation.session_id, tool_use_id)] = 0
                _logger.info(
                    "live_action.match_success session=%s tool_use=%s action_id=%s pids=%d",
                    observation.session_id[:12], tool_use_id[:12],
                    record.action_identity[:12], len(subtree),
                )
            elif len(matching) > 1:
                self._make_ambiguous(session, tool_use_id, record, observation)
            else:
                # T4-a (Plan 14) diagnostic: the decision entered the registry
                # but NO live process matched its action_identity in the
                # create_time window this tick, so it stays awaiting_process
                # and never reaches running_external. Debug-level to stay quiet
                # in production while answering "why isn't it killable?" when a
                # target-machine session enables debug logging.
                _logger.debug(
                    "live_action.no_process_match session=%s tool_use=%s "
                    "action_id=%s observed_pids=%d",
                    observation.session_id[:12], tool_use_id[:12],
                    record.action_identity[:12], len(observation.processes),
                )

    def _matching_processes(
        self,
        record: LiveActionRecord,
        observation: ProcessTreeObservation,
    ) -> list[ProcessIdentity]:
        root = self._roots.get(observation.session_id)
        lower = record.decision_event_at.timestamp() - 0.5
        upper = record.received_at.timestamp() + 10.0
        action = ToolActionIdentity(
            tool_name=record.tool_name,
            execution_mode="external",
            command=record.action_command,
            action_identity=record.action_identity,
        )

        def matches(process: ProcessIdentity) -> bool:
            argv = list(process.argv)
            if record.tool_use_id.startswith("tw:action:"):
                argv = normalize_legacy_process_argv(argv)
            return process_matches_action(argv, action)

        return [
            process
            for process in observation.processes
            if process.create_time > 0
            and lower <= process.create_time <= upper
            and (root is None or process.pid != root.pid)
            and matches(process)
        ]

    @staticmethod
    def _collapse_process_chain(
        matching: list[ProcessIdentity],
        observation: ProcessTreeObservation,
    ) -> list[ProcessIdentity]:
        """Collapse one linear matching ancestor chain to its top process.

        Git Bash can re-exec its forwarding shim with the same arguments, so
        one tool call appears as multiple matching processes in a parent-child
        chain.  Only a complete linear chain is safe to coalesce.  Missing
        ancestry, cycles, sibling matches, and branches remain ambiguous.
        """
        if len(matching) <= 1:
            return matching

        parents = {
            process.pid: process.ppid
            for process in observation.processes
        }
        matched_pids = {process.pid for process in matching}
        matched_ancestors: dict[int, set[int]] = {}

        for match in matching:
            ancestors: set[int] = set()
            seen = {match.pid}
            current = match.ppid
            for _ in range(32):
                if current is None or current not in parents:
                    break
                if current in seen:
                    return matching
                seen.add(current)
                if current in matched_pids:
                    ancestors.add(current)
                current = parents[current]
            else:
                return matching
            matched_ancestors[match.pid] = ancestors

        roots = [
            match
            for match in matching
            if not matched_ancestors[match.pid]
        ]
        if len(roots) != 1:
            return matching

        for index, left in enumerate(matching):
            for right in matching[index + 1:]:
                if (
                    left.pid not in matched_ancestors[right.pid]
                    and right.pid not in matched_ancestors[left.pid]
                ):
                    return matching
        return roots

    @staticmethod
    def _collect_subtree(
        anchor: ProcessIdentity,
        processes: tuple[ProcessIdentity, ...],
    ) -> tuple[ProcessIdentity, ...]:
        children: dict[int, list[ProcessIdentity]] = {}
        for process in processes:
            if process.ppid is not None:
                children.setdefault(process.ppid, []).append(process)
        result: list[ProcessIdentity] = []
        queue = [anchor]
        seen: set[tuple[int, float]] = set()
        while queue:
            process = queue.pop(0)
            identity = (process.pid, process.create_time)
            if identity in seen:
                continue
            seen.add(identity)
            result.append(process)
            queue.extend(children.get(process.pid, ()))
        return tuple(result)

    def _make_ambiguous(
        self,
        session: dict[str, LiveActionRecord],
        tool_use_id: str,
        record: LiveActionRecord,
        observation: ProcessTreeObservation,
    ) -> None:
        self._release_claim(record.session_id, tool_use_id)
        session[tool_use_id] = replace(
            record,
            state="ambiguous",
            process_refs=(),
            last_observed_at=observation.observed_at,
        )
        self._mark_tombstone((record.session_id, tool_use_id))
        _logger.info(
            "live_action.match_ambiguous session=%s tool_use=%s action_id=%s",
            record.session_id[:12], tool_use_id[:12],
            (record.action_identity or "none")[:12],
        )

    def _finish_record(
        self,
        session: dict[str, LiveActionRecord],
        tool_use_id: str,
        record: LiveActionRecord,
        reason: str,
    ) -> None:
        self._release_claim(record.session_id, tool_use_id)
        session[tool_use_id] = replace(record, state="finished")
        self._mark_tombstone((record.session_id, tool_use_id))
        _logger.info(
            "live_action.process_finished session=%s tool_use=%s reason=%s",
            record.session_id[:12], tool_use_id[:12], reason,
        )

    def _build_target(
        self,
        finding_id: str,
        node_id: str,
        session_id: str,
        record: LiveActionRecord,
        root: SessionRootBinding,
    ) -> LiveActionTarget | None:
        """Construct a LiveActionTarget from a matched record."""
        if not record.process_refs:
            return None
        anchor = record.process_refs[0]
        return LiveActionTarget(
            finding_id=finding_id,
            node_id=node_id,
            session_id=session_id,
            tool_use_id=record.tool_use_id,
            action_identity=record.action_identity or "",
            root=ProcessIdentity(
                pid=root.pid or 0,
                create_time=root.create_time or 0.0,
                ppid=None,
                argv=(),
            ),
            root_generation=root.generation,
            root_provenance=root.provenance,
            anchor=anchor,
            subtree=record.process_refs,
            observed_at=record.last_observed_at or record.received_at,
        )

    # ── Internal: lifecycle ────────────────────────────────────────────────

    def _close_session(self, session_id: str) -> None:
        """Mark all actions for *session_id* as finished."""
        session = self._actions.get(session_id, {})
        for tool_use_id, record in list(session.items()):
            if record.state not in ("finished", "expired", "rejected", "ambiguous"):
                self._release_claim(session_id, tool_use_id)
                session[tool_use_id] = replace(record, state="finished")
                self._mark_tombstone((session_id, tool_use_id))
        _logger.info(
            "live_action.process_finished session=%s — all actions closed",
            session_id[:12],
        )
        self._pending_observations.pop(session_id, None)
        self._roots.pop(session_id, None)

    def _release_claim(self, session_id: str, tool_use_id: str) -> None:
        if self._release_action_process is None:
            return
        try:
            self._release_action_process(session_id, tool_use_id)
        except Exception:
            _logger.warning(
                "live_action.owner_release_failed session=%s tool_use=%s",
                session_id[:12],
                tool_use_id[:12],
                exc_info=True,
            )

    def _claim_shared_action(
        self,
        session_id: str,
        tool_use_id: str,
        anchor: ProcessIdentity,
    ) -> bool:
        if self._claim_action_process is None:
            return False
        try:
            return self._claim_action_process(session_id, tool_use_id, anchor)
        except Exception:
            _logger.warning(
                "live_action.owner_claim_failed session=%s tool_use=%s",
                session_id[:12],
                tool_use_id[:12],
                exc_info=True,
            )
            return False

    def _mark_tombstone(self, key: tuple[str, str]) -> None:
        self._tombstones[key] = self._mono() + _TOMBSTONE_TTL_S

    def _sweep(self) -> None:
        """Apply TTL transitions and remove expired terminal records."""
        now = self._mono()
        for session_id, session in list(self._actions.items()):
            for tool_use_id, record in list(session.items()):
                key = (session_id, tool_use_id)
                created = self._created_mono.get(key, now)
                if record.state == "awaiting_process" and now - created >= _PENDING_TTL_S:
                    session[tool_use_id] = replace(record, state="expired")
                    self._mark_tombstone(key)
                    _logger.info(
                        "live_action.match_expired session=%s tool_use=%s action_id=%s",
                        session_id[:12], tool_use_id[:12],
                        (record.action_identity or "none")[:12],
                    )
            if not session:
                self._actions.pop(session_id, None)

        for key, expires_at in list(self._tombstones.items()):
            if now < expires_at:
                continue
            session_id, tool_use_id = key
            session = self._actions.get(session_id)
            record = session.get(tool_use_id) if session is not None else None
            if (
                record is not None
                and record.state == "finished"
                and record.result_success is False
                and record.action_identity
                and record.tool_name in _EXTERNAL_TOOL_ALLOWLIST
                and any(
                    candidate.tool_use_id != tool_use_id
                    and candidate.state in ("awaiting_process", "running_external")
                    and candidate.action_identity == record.action_identity
                    and candidate.decision_event_at >= record.decision_event_at
                    for candidate in session.values()
                )
            ):
                continue
            self._tombstones.pop(key, None)
            if session is not None:
                if record is not None and record.state in (
                    "finished", "expired", "rejected", "ambiguous"
                ):
                    session.pop(tool_use_id, None)
                if not session:
                    self._actions.pop(session_id, None)
            self._created_mono.pop(key, None)
            self._missing_ticks.pop(key, None)
            for event_key in list(self._seen_events):
                if event_key[0] == session_id and event_key[1] == tool_use_id:
                    self._seen_events.pop(event_key, None)

    def _evict_if_needed(
        self,
        protected_key: tuple[str, str] | None = None,
    ) -> None:
        """Enforce capacity without evicting live actions."""
        terminal = {"finished", "expired", "rejected", "ambiguous"}

        def evict_oldest(candidates: list[tuple[float, str, str]]) -> bool:
            if not candidates:
                return False
            _, session_id, tool_use_id = min(candidates)
            self._actions[session_id].pop(tool_use_id, None)
            if not self._actions[session_id]:
                self._actions.pop(session_id, None)
            key = (session_id, tool_use_id)
            self._created_mono.pop(key, None)
            self._tombstones.pop(key, None)
            self._missing_ticks.pop(key, None)
            for event_key in list(self._seen_events):
                if event_key[0] == session_id and event_key[1] == tool_use_id:
                    self._seen_events.pop(event_key, None)
            return True

        for session_id, session in list(self._actions.items()):
            while len(session) > _MAX_PER_SESSION:
                candidates = [
                    (
                        self._created_mono.get((session_id, tool_use_id), 0.0),
                        session_id,
                        tool_use_id,
                    )
                    for tool_use_id, record in session.items()
                    if record.state in terminal
                ]
                if not evict_oldest(candidates):
                    if (
                        protected_key is not None
                        and protected_key[0] == session_id
                        and protected_key[1] in session
                    ):
                        session.pop(protected_key[1], None)
                        self._created_mono.pop(protected_key, None)
                    _logger.warning(
                        "live_action.registry_capacity session=%s limit=%d "
                        "new_action_rejected=true",
                        session_id[:12], _MAX_PER_SESSION,
                    )
                    break

        while sum(len(session) for session in self._actions.values()) > _MAX_TOTAL:
            candidates = [
                (self._created_mono.get((session_id, tool_use_id), 0.0), session_id, tool_use_id)
                for session_id, session in self._actions.items()
                for tool_use_id, record in session.items()
                if record.state in terminal
            ]
            if not evict_oldest(candidates):
                if protected_key is not None:
                    session = self._actions.get(protected_key[0], {})
                    session.pop(protected_key[1], None)
                    self._created_mono.pop(protected_key, None)
                _logger.warning(
                    "live_action.registry_capacity total_limit=%d new_action_rejected=true",
                    _MAX_TOTAL,
                )
                break
