"""Harness-side transport and accounting for the unified native session (C32).

The approved runner starts :func:`serve_run` once, owns the C31 receipt cell
and provides the real observation entry.  CLI/bridge peers talk to it through
one run-private Windows named pipe or Unix domain socket, carrying only
length-framed UTF-8 JSON.  Pickle, network listeners and raw log text never
cross this boundary.

``submit`` is deliberately host-neutral: a timeout, a closed pipe or an
unwritable socket raises :class:`InstrumentationFailed` and leaves the host's
native permission untouched.  Only the bound runner may supply evidence and
usage; :func:`observe_usage` forwards them to C12 without inventing a row.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import struct
import threading
from collections.abc import Callable, Mapping
from dataclasses import replace
from multiprocessing.connection import Client, Listener
from pathlib import Path
from types import MappingProxyType
from typing import Any

from src.engine.agent_adapters.harness_identity import canonical_harness_name
from src.engine.agent_adapters.native_session import (
    Binding,
    MemoryTransaction,
    NativeSession,
    SessionTransaction,
    TransactionConflict,
    open_session,
    project_event_to_binding,
)
from src.engine.detection.redundancy.online_engine import FinalizeResult
from src.engine.modeling.observation.records import ReplayEvent
from src.engine.modeling.graph.direct_agent import (
    DirectGraphContext,
    DirectGraphDialect,
)
from src.engine.modeling.metrics.provider_usage import (
    AttemptMeta,
    ingest_attempt,
)
from src.engine.modeling.metrics.rq4_accounting import (
    TrajectoryLedger,
    TrajectorySummary,
)
from src.engine.modeling.observation.actions import adapt_call
from src.harness.receipt_store import (
    Receipt,
    ReceiptStore,
    SessionKey,
    StateConflict,
)

__all__ = [
    "InstrumentationFailed",
    "NativeRun",
    "TrajectoryAborted",
    "address_for",
    "observe_usage",
    "run_for",
    "serve_run",
    "stop_run",
    "submit",
]

_MAX_FRAME = 8 * 1024 * 1024
_SOCKET_NAME = "native_session.sock"
_POSIX_SOCKET_PATH_LIMIT = 96
_LISTENER_BACKLOG = 64
_RUNS: dict[str, "NativeRun"] = {}


class InstrumentationFailed(RuntimeError):
    """The local observation channel could not deliver this event."""

    code = "instrumentation_failed"

    def __init__(self, reason: str = "instrumentation_failed") -> None:
        self.reason = reason
        if reason == self.code:
            super().__init__(self.code)
        else:
            super().__init__(f"{self.code}: {reason}")


class TrajectoryAborted(RuntimeError):
    """One run sample is polluted; its trajectory may not be emitted."""

    code = "trajectory_aborted"

    def __init__(self, reason: str = "trajectory_aborted") -> None:
        self.reason = reason
        super().__init__(reason)


def _family() -> str:
    return "AF_PIPE" if os.name == "nt" else "AF_UNIX"


def address_for(root: Path) -> str:
    """The run-private pipe/socket address derived from its directory."""

    root = root if isinstance(root, Path) else Path(root)
    resolved = root.resolve()
    if os.name == "nt":
        digest = hashlib.sha256(
            str(resolved).encode("utf-8")
        ).hexdigest()[:24]
        return rf"\\.\pipe\rq4-native-{digest}"
    candidate = str(resolved / _SOCKET_NAME)
    if len(candidate.encode("utf-8")) <= _POSIX_SOCKET_PATH_LIMIT:
        root.mkdir(parents=True, exist_ok=True)
        return candidate
    digest = hashlib.sha256(
        str(resolved).encode("utf-8")
    ).hexdigest()[:24]
    return f"/tmp/rq4-{digest}.sock"


def _canonical(value: object) -> str:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
        default=str,
    )


def _send(connection, payload: Mapping[str, object]) -> None:
    body = _canonical(dict(payload)).encode("utf-8")
    if len(body) > _MAX_FRAME:
        raise ValueError("frame_too_large")
    connection.send_bytes(struct.pack(">I", len(body)) + body)


def _recv(connection) -> dict[str, object]:
    frame = connection.recv_bytes()
    if len(frame) < 4:
        raise ValueError("short_frame")
    length = struct.unpack(">I", frame[:4])[0]
    if length != len(frame) - 4 or length > _MAX_FRAME:
        raise ValueError("bad_frame")
    payload = json.loads(frame[4:].decode("utf-8"))
    if not isinstance(payload, Mapping):
        raise ValueError("not_an_object")
    return dict(payload)


class _EngineTransaction:
    """Adapt the durable C31 store to the engine's injected protocol."""

    def __init__(self, store: ReceiptStore, key: SessionKey) -> None:
        self._store = store
        self._key = key
        self.epoch = 0

    @staticmethod
    def _delivery_ids(body: Mapping[str, object]) -> tuple[str, ...]:
        ids: list[str] = []
        decisions = body.get("decisions")
        if isinstance(decisions, (list, tuple)):
            for item in decisions:
                if not isinstance(item, Mapping):
                    continue
                payload = item.get("payload")
                if isinstance(payload, Mapping):
                    delivery_id = payload.get("delivery_id")
                    if isinstance(delivery_id, str) and delivery_id:
                        ids.append(delivery_id)
        return tuple(ids)

    def transact(
        self,
        *,
        event_id: str,
        digest: str,
        compute: Callable[[int], dict[str, object]],
    ) -> Mapping[str, object]:
        def apply(seq: int) -> Receipt:
            body = dict(compute(seq))
            return Receipt(
                seq=seq,
                body=body,
                delivery_ids=self._delivery_ids(body),
            )

        try:
            receipt = self._store.transact(
                self._key,
                epoch=self.epoch,
                event_id=event_id,
                digest=digest,
                apply=apply,
            )
        except StateConflict as exc:
            raise TransactionConflict(exc.reason) from exc
        return dict(receipt.body)

    def ack(
        self, *, delivery_id: str, stage: str, evidence_id: str
    ) -> bool:
        try:
            self._store.ack(
                self._key,
                epoch=self.epoch,
                delivery_id=delivery_id,
                stage=stage,
                evidence_id=evidence_id,
            )
        except StateConflict as exc:
            raise TransactionConflict(exc.reason) from exc
        return True


_HOST_DIALECT_SPECS: dict[str, tuple[str, str, str, str]] = {
    "claude": (
        "entire-claude",
        "claude-native-hook",
        "claude_hook",
        "claude_tool_use",
    ),
    "codex": (
        "entire-codex",
        "codex-native-hook",
        "codex_hook",
        "codex_tool_use",
    ),
    "opencode": (
        "entire-opencode",
        "opencode-native-plugin",
        "opencode_hook",
        "opencode_tool_use",
    ),
    "dsh": (
        "claude-dsh",
        "dsh-native-plugin",
        "dsh_hook",
        "dsh_tool_use",
    ),
}
_DSH_LIVE_HOST_KEY = "rq4_live_host"
_DSH_LIVE_HOST_VALUE = "dsh"


def _default_context(binding: Binding) -> DirectGraphContext:
    canonical = canonical_harness_name(binding.scope[0])
    if canonical is None or canonical not in _HOST_DIALECT_SPECS:
        raise ValueError(f"unknown_host: {binding.scope[0]!r}")
    dialect_name, channel, source_ref_type, tool_call_ref_type = (
        _HOST_DIALECT_SPECS[canonical]
    )
    platform = binding.path_platform or (
        "windows" if os.name == "nt" else "posix"
    )
    trace_context = {
        "source": "github",
        "channel": channel,
        "dialect": dialect_name,
        "path_platform": platform,
        "cwd": None,
    }

    def project_tool(*args, **kwargs):
        raise NotImplementedError("live graphs adapt calls directly")

    def adapt_live_call(call, request_event):
        adapted = adapt_call(
            call,
            trace_context,
            cwd=(
                request_event.cwd
                if request_event is not None
                else None
            ),
        )
        if canonical != "dsh":
            return adapted
        facts = tuple(
            (key, value)
            for key, value in adapted.extra_facts
            if key != _DSH_LIVE_HOST_KEY
        ) + ((_DSH_LIVE_HOST_KEY, _DSH_LIVE_HOST_VALUE),)
        return replace(adapted, extra_facts=facts)

    return DirectGraphContext(
        dialect=DirectGraphDialect(
            node_prefix="",
            source_ref_type=source_ref_type,
            tool_call_ref_type=tool_call_ref_type,
            edge_prefix="RQ4",
        ),
        project_tool=project_tool,
        scoped_action_key=lambda session_id, run_id, agent_id, call_id: (
            f"{session_id}:{call_id}"
        ),
        adapt_call=adapt_live_call,
    )


def _isolate_semantic_runtime(semantic: Any) -> Any:
    """Clone semantic providers per dynamic scope so bind_attempt_sink never aliases parent."""
    if semantic is None:
        return None
    intent_provider = getattr(semantic, "intent_provider", None)
    if intent_provider is not None and callable(getattr(intent_provider, "bind_attempt_sink", None)):
        try:
            intent_provider = copy.copy(intent_provider)
        except Exception:  # noqa: BLE001 - fall back cleanly for uncopyable doubles
            pass
    f6_client = getattr(semantic, "f6_client", None)
    if f6_client is not None and callable(getattr(f6_client, "bind_attempt_sink", None)):
        try:
            f6_client = copy.copy(f6_client)
        except Exception:  # noqa: BLE001
            pass
    return replace(semantic, intent_provider=intent_provider, f6_client=f6_client)


class NativeRun:
    """The approved runner: one run directory, one transport, one finish."""

    def __init__(
        self,
        root: Path,
        bindings: Mapping[SessionKey, Binding],
        dispatch: Callable[[Binding, Mapping[str, object]], Receipt] | None = None,
        *,
        sessions: Mapping[SessionKey, NativeSession] | None = None,
        contexts: Mapping[SessionKey, DirectGraphContext] | None = None,
        owner: str | None = None,
        pricing: object | None = None,
        session_dispatch: (
            Callable[[NativeSession, Mapping[str, object]], Receipt] | None
        ) = None,
        adopt_host_session_id: bool = False,
    ) -> None:
        if (dispatch is None) == (session_dispatch is None):
            # Exactly one entry point owns a run: the bind-only old path or
            # the runner-owned session path, never both at once.
            raise ValueError(
                "exactly one of dispatch or session_dispatch is required"
            )
        self._root = Path(root)
        self._key = str(self._root.resolve())
        self._bindings = dict(bindings)
        self._dispatch = dispatch
        self._session_dispatch = session_dispatch
        self._adopt_host_session_id = bool(adopt_host_session_id)
        self._contexts = dict(contexts) if contexts is not None else None
        self._adoption_lock = threading.RLock()
        self._root_binding_by_host: dict[str, SessionKey] = {}
        self._adopted_root_sessions: dict[str, str] = {}
        self._adopted_root_runs: dict[str, str] = {}
        self._adopted_root_actors: dict[str, str | None] = {}
        self._session_bindings: dict[tuple[str, str, str], SessionKey] = {}
        self._known_sessions_by_host: dict[tuple[str, str], SessionKey] = {}
        self._session_parents: dict[tuple[str, str], str | None] = {}
        self._adopted_key_to_session: dict[SessionKey, str] = {}
        self._delivery_owners: dict[str, SessionKey] = {}
        if self._adopt_host_session_id:
            for key in self._bindings:
                canonical = canonical_harness_name(key.host) or key.host
                if canonical in self._root_binding_by_host:
                    raise ValueError(
                        f"ambiguous_adoption_bindings: host={canonical!r}"
                    )
                self._root_binding_by_host[canonical] = key
        self._store = ReceiptStore(self._root, owner=owner)
        self._owner = self._store.owner
        self._listener: Listener | None = None
        self._address: str | None = None
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self.sessions: dict[SessionKey, NativeSession] = {}
        self._transactions: dict[SessionKey, SessionTransaction] = {}
        self.pricing = pricing
        self.trajectory_summaries: dict[int, TrajectorySummary | None] = {}
        self.summary_calls: dict[int, int] = {}
        self.finish_calls: dict[SessionKey, int] = {}
        # A sample that failed after entering the callback is polluted; its
        # own key and every session sharing the ledger are refused from then
        # on and can never be emitted by ``finish``.
        self.aborted_keys: set[SessionKey] = set()
        self.aborted_ledgers: set[int] = set()
        self.aborted = False

        for key, session in dict(sessions or {}).items():
            self._register_session(key, session)
        if self._session_dispatch is not None:
            # The session-mode runner always owns one instance per binding so
            # the callback can only ever receive the cached object.
            for key, binding in self._bindings.items():
                if key in self.sessions:
                    continue
                context = (
                    contexts.get(key) if contexts is not None else None
                )
                self._register_session(
                    key,
                    open_session(
                        binding,
                        context
                        if context is not None
                        else _default_context(binding),
                    ),
                )
            return
        for key, binding in self._bindings.items():
            if key in self.sessions:
                continue
            if contexts is not None and key in contexts:
                self._register_session(
                    key, open_session(binding, contexts[key])
                )
            elif contexts is None and sessions is None:
                # The approved runner holds one instance per binding even
                # before the first event arrives.
                self._register_session(
                    key, open_session(binding, _default_context(binding))
                )

    @property
    def store(self) -> ReceiptStore:
        return self._store

    @property
    def root(self) -> Path:
        return self._root

    @property
    def owner(self) -> str:
        return self._owner

    @property
    def adopted_session_ids(self) -> Mapping[SessionKey, str]:
        with self._adoption_lock:
            return MappingProxyType(dict(self._adopted_key_to_session))

    @property
    def adopted_lineage(self) -> Mapping[str, Mapping[str, object]]:
        with self._adoption_lock:
            out: dict[str, dict[str, object]] = {}
            for (canonical, session_id), parent in self._session_parents.items():
                actors = sorted(
                    {
                        actor
                        for (h, s, actor) in self._session_bindings
                        if h == canonical and s == session_id
                    }
                )
                out[session_id] = {
                    "host": canonical,
                    "session_id": session_id,
                    "parent_session_id": parent,
                    "role": "root" if parent is None else "descendant",
                    "actors": tuple(actors),
                }
            return MappingProxyType(out)

    def _register_session(
        self, key: SessionKey, session: NativeSession
    ) -> None:
        if self._session_dispatch is not None:
            # The durable write is the runner's outer ``store.transact``; the
            # session may only dedup its own events in process and buffer
            # acknowledgements, so it never reopens BEGIN IMMEDIATE.
            transaction: SessionTransaction = MemoryTransaction()
        else:
            transaction = _EngineTransaction(self._store, key)
        if isinstance(session, NativeSession):
            # The runner owns the one shared report: a daily session-end
            # finish may finalize this actor, but it must not summarize the
            # ledger before the remaining actors have ended.
            session.attach_transaction(transaction, defer_summary=True)
        else:
            # Preserve the historical call shape for injected test doubles.
            session.attach_transaction(transaction)
        self.sessions[key] = session
        self._transactions[key] = transaction

    def _abort_sample(
        self, key: SessionKey, session: NativeSession | None = None
    ) -> None:
        """Mark the sample abnormal and refuse its whole shared ledger."""

        self.aborted = True
        self.aborted_keys.add(key)
        if session is None:
            session = self.sessions.get(key)
        ledger = getattr(session, "ledger", None) if session is not None else None
        if ledger is not None:
            self.aborted_ledgers.add(id(ledger))

    def _is_aborted(self, key: SessionKey) -> bool:
        if key in self.aborted_keys:
            return True
        session = self.sessions.get(key)
        if session is None:
            return False
        return id(session.ledger) in self.aborted_ledgers

    def session_for(
        self,
        key: SessionKey,
        context: DirectGraphContext | None = None,
    ) -> NativeSession:
        """Return the cached session; build the governor at most once."""

        session = self.sessions.get(key)
        if session is not None:
            return session
        binding = self._bindings[key]
        session = open_session(
            binding,
            context if context is not None else _default_context(binding),
        )
        self._register_session(key, session)
        return session

    def start(self) -> None:
        if self._thread is not None:
            return
        addr = address_for(self._root)
        self._address = addr
        self._listener = Listener(
            addr, family=_family(), backlog=_LISTENER_BACKLOG
        )
        self._thread = threading.Thread(
            target=self._serve, name="rq4-native-run", daemon=True
        )
        self._thread.start()

    def stop(self, *, join_timeout: float = 2.0) -> None:
        self._stop.set()
        listener = self._listener
        self._listener = None
        addr = self._address
        self._address = None
        if listener is not None:
            try:
                wake = Client(
                    addr or address_for(self._root), family=_family()
                )
                _send(wake, {"host": "", "event": {}})
                wake.poll(0.2)
                wake.close()
            except Exception:  # noqa: BLE001 - wake is best effort
                pass
            try:
                listener.close()
            except Exception:  # noqa: BLE001 - close is best effort
                pass
        thread = self._thread
        self._thread = None
        if thread is not None:
            thread.join(timeout=max(0.0, float(join_timeout)))
        if os.name != "nt" and addr:
            try:
                Path(addr).unlink(missing_ok=True)
            except OSError:
                pass


    # Every SessionKey coordinate the caller may state explicitly at the top
    # level of the frame.  Host selects the candidate set; these narrow it.
    _ROUTING_FIELDS = (
        "run_id",
        "session_id",
        "actor",
        "generation",
        "arm",
        "revision",
        "version",
    )

    def _host_matches(self, key_host: str, host: str) -> bool:
        """Whether this frame's host can select that binding's key.

        The runner-owned session path compares the shared canonical identity,
        so the proven ``claude_code`` submit host reaches a binding registered
        as ``claude`` and vice versa.  The binding keeps the spelling the
        caller registered.  The old bind-only path keeps its exact literal
        match, and an unrecognised host never matches None-to-None.
        """

        if key_host == host:
            return True
        if self._session_dispatch is None:
            return False
        canonical = canonical_harness_name(host)
        return (
            canonical is not None
            and canonical == canonical_harness_name(key_host)
        )

    def _key_for_host(
        self, host: str, event: Mapping[str, object]
    ) -> SessionKey | None:
        candidates = [
            key
            for key in self._bindings
            if self._host_matches(key.host, host)
        ]
        for name in self._ROUTING_FIELDS:
            value = event.get(name)
            if value is None:
                # Missing hints keep the old trust boundary: they neither
                # prove nor disprove a binding, so they do not narrow.
                continue
            if name == "generation":
                # ``True == 1`` and ``False == 0`` in Python, but a bool is
                # never a session generation; require an exact int match.
                candidates = [
                    key
                    for key in candidates
                    if type(value) is type(key.generation)
                    and key.generation == value
                ]
            else:
                candidates = [
                    key
                    for key in candidates
                    if getattr(key, name) == value
                ]
            if not candidates:
                return None
        return candidates[0] if len(candidates) == 1 else None

    @staticmethod
    def _non_blank(value: object) -> str | None:
        return value.strip() if isinstance(value, str) and value.strip() else None

    @staticmethod
    def _is_ack_only_event(event: Mapping[str, object]) -> bool:
        kind = event.get("kind")
        if kind == "ack":
            return True
        if (
            event.get("delivery_id") is not None
            and event.get("stage") in {"written", "host_applied", "model_visible"}
            and event.get("event") in {None, "ack"}
            and event.get("name") in {None, "ack"}
        ):
            return True
        return False

    def _matches_root_metadata(
        self, root_key: SessionKey, event: Mapping[str, object]
    ) -> bool:
        for field_name in ("generation", "arm", "revision", "version"):
            value = event.get(field_name)
            if value is None:
                continue
            expected = getattr(root_key, field_name)
            if field_name == "generation":
                if type(value) is not type(expected) or value != expected:
                    return False
            elif value != expected:
                return False
        return True

    def _traces_to_root(
        self, canonical: str, parent_sid: str, root_sid: str
    ) -> bool:
        visited: set[str] = set()
        cursor: str | None = parent_sid
        while cursor is not None:
            if cursor == root_sid:
                return True
            if cursor in visited:
                return False
            visited.add(cursor)
            cursor = self._session_parents.get((canonical, cursor))
        return False

    def _register_dynamic_key(
        self,
        canonical: str,
        root_key: SessionKey,
        *,
        session_id: str,
        actor: str,
        parent_session_id: str | None,
    ) -> SessionKey | None:
        root_binding = self._bindings[root_key]
        new_key = SessionKey(
            host=root_key.host,
            run_id=root_key.run_id,
            session_id=session_id,
            actor=actor,
            generation=root_key.generation,
            arm=root_key.arm,
            revision=root_key.revision,
            version=root_key.version,
        )
        if new_key in self._bindings:
            return new_key
        new_binding = replace(
            root_binding,
            scope=(
                root_binding.scope[0],
                root_binding.scope[1],
                session_id,
                actor,
                root_binding.scope[4],
            ),
            semantic=_isolate_semantic_runtime(root_binding.semantic),
        )
        self._bindings[new_key] = new_binding
        context = (
            self._contexts.get(root_key)
            if self._contexts is not None
            else None
        )
        session = open_session(
            new_binding,
            context if context is not None else _default_context(new_binding),
        )
        self._register_session(new_key, session)
        if parent_session_id is None and isinstance(session, NativeSession):
            # Inherit confirmed human user prompts across same-root actor switches (e.g. main -> build).
            root_session = self.sessions.get(root_key)
            if isinstance(root_session, NativeSession):
                try:
                    root_events = root_session.detection_session._builder.observed_events
                except AttributeError:
                    root_events = ()
                prompt_idx = 0
                for ev in root_events:
                    if (
                        isinstance(ev, ReplayEvent)
                        and ev.kind == "message"
                        and ev.role == "user"
                        and (ev.origin or "human") == "human"
                    ):
                        prompt_idx += 1
                        inherited_ev = replace(
                            ev,
                            trace_id=session.session_id,
                            event_id=f"inherited:{actor}:{ev.event_id}",
                        )
                        session.boundary(
                            turn=f"inherited-root-{prompt_idx}",
                            kind="user",
                            event=inherited_ev,
                        )
        self._session_bindings[(canonical, session_id, actor)] = new_key
        self._known_sessions_by_host.setdefault(
            (canonical, session_id), new_key
        )
        self._session_parents.setdefault(
            (canonical, session_id), parent_session_id
        )
        self._adopted_key_to_session[new_key] = session_id
        return new_key

    def _resolve_or_adopt_key(
        self, host: str, event: Mapping[str, object]
    ) -> SessionKey | None:
        canonical = canonical_harness_name(host) or host
        root_key = self._root_binding_by_host.get(canonical)
        if root_key is None or not self._host_matches(root_key.host, host):
            return None
        if not self._matches_root_metadata(root_key, event):
            return None

        with self._adoption_lock:
            if self._is_ack_only_event(event):
                delivery_id = self._non_blank(event.get("delivery_id"))
                if delivery_id is None:
                    return None
                owner_key = self._delivery_owners.get(delivery_id)
                if owner_key is None:
                    return None
                owner_canonical = (
                    canonical_harness_name(owner_key.host) or owner_key.host
                )
                return owner_key if owner_canonical == canonical else None

            incoming_sid = self._non_blank(event.get("session_id"))
            if incoming_sid is None:
                return None
            incoming_run = self._non_blank(event.get("run_id"))
            raw_agent = event.get("agent")
            incoming_actor = (
                self._non_blank(event.get("actor"))
                or self._non_blank(event.get("agent_id"))
                or (
                    self._non_blank(raw_agent)
                    if isinstance(raw_agent, str)
                    else None
                )
            )
            parent_sid = (
                self._non_blank(event.get("parent_session_id"))
                or self._non_blank(event.get("parentSession"))
                or self._non_blank(event.get("parent_session"))
            )

            root_sid = self._adopted_root_sessions.get(canonical)
            if root_sid is None:
                # First root frame: reject premature child frames and cross-run frames.
                if parent_sid is not None:
                    return None
                if (
                    incoming_run is not None
                    and incoming_run != root_key.run_id
                    and incoming_run != incoming_sid
                ):
                    return None
                self._adopted_root_sessions[canonical] = incoming_sid
                self._adopted_root_runs[canonical] = (
                    incoming_run or root_key.run_id
                )
                self._adopted_root_actors[canonical] = incoming_actor
                self._session_bindings[
                    (canonical, incoming_sid, root_key.actor)
                ] = root_key
                if incoming_actor is not None:
                    self._session_bindings[
                        (canonical, incoming_sid, incoming_actor)
                    ] = root_key
                self._known_sessions_by_host[(canonical, incoming_sid)] = (
                    root_key
                )
                self._session_parents[(canonical, incoming_sid)] = None
                self._adopted_key_to_session[root_key] = incoming_sid
                return root_key

            if incoming_sid == root_sid:
                if parent_sid is not None:
                    return None
                if incoming_run is not None and incoming_run not in {
                    root_key.run_id,
                    self._adopted_root_runs[canonical],
                }:
                    return None
                if (
                    incoming_actor is None
                    or incoming_actor == self._adopted_root_actors[canonical]
                    or incoming_actor == root_key.actor
                ):
                    return root_key
                existing = self._session_bindings.get(
                    (canonical, root_sid, incoming_actor)
                )
                if existing is not None:
                    return existing
                return self._register_dynamic_key(
                    canonical,
                    root_key,
                    session_id=root_sid,
                    actor=incoming_actor,
                    parent_session_id=None,
                )

            # Different session_id: must already be registered OR carry valid
            # host-native parent proof tracing back to root_sid.
            if incoming_run is not None and incoming_run not in {
                root_key.run_id,
                self._adopted_root_runs[canonical],
                incoming_sid,
            }:
                return None

            if (canonical, incoming_sid) in self._known_sessions_by_host:
                recorded_parent = self._session_parents.get(
                    (canonical, incoming_sid)
                )
                if parent_sid is not None and parent_sid != recorded_parent:
                    return None
                rep = self._known_sessions_by_host[(canonical, incoming_sid)]
                actor_name = incoming_actor or rep.actor
                existing = self._session_bindings.get(
                    (canonical, incoming_sid, actor_name)
                )
                if existing is not None:
                    return existing
                return self._register_dynamic_key(
                    canonical,
                    root_key,
                    session_id=incoming_sid,
                    actor=actor_name,
                    parent_session_id=recorded_parent,
                )

            if parent_sid is None or parent_sid == incoming_sid:
                return None
            if (canonical, parent_sid) not in self._known_sessions_by_host:
                return None
            if not self._traces_to_root(canonical, parent_sid, root_sid):
                return None
            child_actor = incoming_actor or f"subagent:{incoming_sid}"
            return self._register_dynamic_key(
                canonical,
                root_key,
                session_id=incoming_sid,
                actor=child_actor,
                parent_session_id=parent_sid,
            )

    def _serve(self) -> None:
        listener = self._listener
        if listener is None:
            return
        while not self._stop.is_set():
            try:
                connection = listener.accept()
            except (OSError, EOFError):
                break
            try:
                self._handle(connection)
            except Exception:  # noqa: BLE001 - one peer never kills the run
                pass
            finally:
                try:
                    connection.close()
                except OSError:
                    pass

    def _handle(self, connection) -> None:
        try:
            request = _recv(connection)
        except Exception:  # noqa: BLE001 - any malformed frame is rejected
            try:
                _send(connection, {"error": "invalid_payload"})
            except Exception:  # noqa: BLE001
                pass
            return
        host = request.get("host")
        event = request.get("event")
        if not isinstance(host, str) or not isinstance(event, Mapping):
            _send(connection, {"error": "invalid_payload"})
            return
        event = dict(event)
        parsed: tuple[str, str, int] | None = None
        if self._adopt_host_session_id:
            canonical = canonical_harness_name(host) or host
            if canonical not in self._root_binding_by_host:
                _send(connection, {"error": "unknown_host"})
                return
            parsed = self._parse_event(connection, event)
            if parsed is None:
                return
            key = self._resolve_or_adopt_key(host, event)
        else:
            key = self._key_for_host(host, event)
        if key is None:
            _send(connection, {"error": "unknown_host"})
            return
        if self._session_dispatch is not None:
            self._handle_session_dispatch(
                connection, key, event, parsed=parsed
            )
        else:
            self._handle_bind_dispatch(
                connection, key, event, parsed=parsed
            )

    def _parse_event(
        self, connection, event: Mapping[str, object]
    ) -> tuple[str, str, int] | None:
        event_id = event.get("event_id")
        if not isinstance(event_id, str) or not event_id:
            _send(connection, {"error": "invalid_event"})
            return None
        digest = event.get("digest")
        if not isinstance(digest, str) or not digest:
            digest = hashlib.sha256(
                _canonical(event).encode("utf-8")
            ).hexdigest()
        epoch = event.get("epoch", 0)
        if (
            isinstance(epoch, bool)
            or not isinstance(epoch, int)
            or epoch < 0
        ):
            _send(connection, {"error": "invalid_epoch"})
            return None
        return event_id, digest, epoch

    def _handle_bind_dispatch(
        self,
        connection,
        key: SessionKey,
        event: Mapping[str, object],
        *,
        parsed: tuple[str, str, int] | None = None,
    ) -> None:
        if parsed is None:
            parsed = self._parse_event(connection, event)
        if parsed is None:
            return
        event_id, digest, epoch = parsed
        dispatched_event = (
            project_event_to_binding(event, self._bindings[key])
            if self._adopt_host_session_id
            else event
        )
        transaction = self._transactions.get(key)
        if isinstance(transaction, _EngineTransaction):
            transaction.epoch = epoch
        dispatch = self._dispatch
        assert dispatch is not None

        def apply(seq: int) -> Receipt:
            receipt = dispatch(self._bindings[key], dispatched_event)
            if not isinstance(receipt, Receipt):
                raise TypeError("dispatch must return a Receipt")
            return Receipt(
                seq=seq,
                body=dict(receipt.body),
                delivery_ids=tuple(receipt.delivery_ids),
                valid=receipt.valid,
                written_delivery_ids=receipt.written_delivery_ids,
                delivery_texts=(
                    dict(receipt.delivery_texts)
                    if isinstance(receipt.delivery_texts, Mapping)
                    else None
                ),
            )

        try:
            receipt = self._store.transact(
                key,
                epoch=epoch,
                event_id=event_id,
                digest=digest,
                apply=apply,
            )
        except StateConflict as exc:
            _send(connection, {"error": exc.reason})
            return
        except Exception:  # noqa: BLE001 - never leak raw payload text
            _send(connection, {"error": "dispatch_failed"})
            return
        if receipt.delivery_ids:
            with self._adoption_lock:
                for delivery_id in receipt.delivery_ids:
                    self._delivery_owners[delivery_id] = key
        wire_response: dict[str, object] = {
            "seq": receipt.seq,
            "body": receipt.body,
            "delivery_ids": list(receipt.delivery_ids),
        }
        if receipt.written_delivery_ids is not None:
            wire_response["written_delivery_ids"] = list(
                receipt.written_delivery_ids
            )
        if isinstance(receipt.delivery_texts, Mapping) and receipt.delivery_texts:
            wire_response["delivery_texts"] = dict(receipt.delivery_texts)
        _send(connection, wire_response)

    def _handle_session_dispatch(
        self,
        connection,
        key: SessionKey,
        event: Mapping[str, object],
        *,
        parsed: tuple[str, str, int] | None = None,
    ) -> None:
        # A polluted sample refuses every further frame on its trajectory.
        if self._is_aborted(key):
            _send(connection, {"error": "trajectory_aborted"})
            return
        if parsed is None:
            parsed = self._parse_event(connection, event)
        if parsed is None:
            return
        event_id, digest, epoch = parsed
        dispatched_event = (
            project_event_to_binding(event, self._bindings[key])
            if self._adopt_host_session_id
            else event
        )
        session = self.sessions.get(key)
        if session is None:
            # The session-mode runner pre-builds every binding, so this only
            # guards an injected partial map; identity is preserved.
            session = self.session_for(key)
        transaction = self._transactions.get(key)
        session_dispatch = self._session_dispatch
        assert session_dispatch is not None
        started = False

        def apply(seq: int) -> Receipt:
            nonlocal started
            started = True
            receipt = session_dispatch(session, dispatched_event)
            if not isinstance(receipt, Receipt):
                raise TypeError("session_dispatch must return a Receipt")
            return Receipt(
                seq=seq,
                body=dict(receipt.body),
                delivery_ids=tuple(receipt.delivery_ids),
                valid=receipt.valid,
                written_delivery_ids=receipt.written_delivery_ids,
                delivery_texts=(
                    dict(receipt.delivery_texts)
                    if isinstance(receipt.delivery_texts, Mapping)
                    else None
                ),
            )

        def acknowledgments():
            # Only the confirmations this callback accepted and buffered are
            # folded into the one outer commit; a replay never calls ``apply``
            # so it never drains a duplicate.
            if isinstance(transaction, MemoryTransaction):
                return transaction.drain_acks()
            return ()

        try:
            receipt = self._store.transact(
                key,
                epoch=epoch,
                event_id=event_id,
                digest=digest,
                apply=apply,
                acknowledgments=acknowledgments,
            )
        except StateConflict as exc:
            if started:
                # The callback ran (and may have buffered acks) before this
                # conflict; the in-memory sample is now polluted.
                self._abort_sample(key, session)
                _send(connection, {"error": TrajectoryAborted.code})
            else:
                # Old epoch, digest conflict or a rejected frame never
                # entered the callback: keep the existing error handling.
                _send(connection, {"error": exc.reason})
            return
        except Exception:  # noqa: BLE001 - never leak raw payload text
            if started:
                self._abort_sample(key, session)
                _send(connection, {"error": TrajectoryAborted.code})
            else:
                _send(connection, {"error": "dispatch_failed"})
            return
        if receipt.delivery_ids:
            with self._adoption_lock:
                for delivery_id in receipt.delivery_ids:
                    self._delivery_owners[delivery_id] = key
        wire_response: dict[str, object] = {
            "seq": receipt.seq,
            "body": receipt.body,
            "delivery_ids": list(receipt.delivery_ids),
        }
        if receipt.written_delivery_ids is not None:
            wire_response["written_delivery_ids"] = list(
                receipt.written_delivery_ids
            )
        if isinstance(receipt.delivery_texts, Mapping) and receipt.delivery_texts:
            wire_response["delivery_texts"] = dict(receipt.delivery_texts)
        _send(connection, wire_response)


    def finish(
        self,
    ) -> tuple[FinalizeResult, TrajectorySummary | None]:
        """Finalize every actor once and retain one summary per trajectory.

        The runner first lets each actor finalize detection and sync its own
        end timings into the shared ledger.  Only after every actor is
        complete does it ask one representative governor for the single
        ledger report, so no actor's end data can be missing and the report is
        never built twice.
        """

        if not self.sessions:
            raise RuntimeError("no sessions to finish")
        for key in self.sessions:
            if self._is_aborted(key):
                # Never emit a trajectory built on a polluted sample.
                raise TrajectoryAborted("aborted trajectory cannot finish")
        results: dict[SessionKey, FinalizeResult] = {}
        representatives: dict[int, NativeSession] = {}
        for key, session in self.sessions.items():
            # Defer the shared-ledger report until everyone has ended.
            result, _summary = session.finish(
                pricing=self.pricing, summarize_usage=False
            )
            results[key] = result
            self.finish_calls[key] = session.finalize_calls
            representatives.setdefault(id(session.ledger), session)
        # One report per unique shared ledger, built now that every actor's
        # end data is present.  The session caches the report, so a repeated
        # runner finish returns the identical summary without summarizing.
        for trajectory, session in representatives.items():
            if trajectory in self.trajectory_summaries:
                continue
            _result, summary = session.finish(
                pricing=self.pricing, summarize_usage=True
            )
            self.trajectory_summaries[trajectory] = summary
            self.summary_calls[trajectory] = 1
        first_key = next(iter(results))
        ledger = self.sessions[first_key].ledger
        return results[first_key], self.trajectory_summaries.get(id(ledger))


def _run_key(root: Path) -> str:
    return str(Path(root).resolve())


def serve_run(
    root: Path,
    bindings: Mapping[SessionKey, Binding],
    dispatch: Callable[[Binding, Mapping[str, object]], Receipt] | None = None,
    *,
    sessions: Mapping[SessionKey, NativeSession] | None = None,
    contexts: Mapping[SessionKey, DirectGraphContext] | None = None,
    owner: str | None = None,
    pricing: object | None = None,
    session_dispatch: (
        Callable[[NativeSession, Mapping[str, object]], Receipt] | None
    ) = None,
    adopt_host_session_id: bool = False,
) -> None:
    """Start the run-private channel; the approved runner calls this once."""

    run = NativeRun(
        root,
        bindings,
        dispatch,
        sessions=sessions,
        contexts=contexts,
        owner=owner,
        pricing=pricing,
        session_dispatch=session_dispatch,
        adopt_host_session_id=adopt_host_session_id,
    )
    _RUNS[_run_key(root)] = run
    run.start()


def run_for(root: Path) -> NativeRun | None:
    return _RUNS.get(_run_key(root))


def stop_run(root: Path, *, join_timeout: float = 2.0) -> None:
    run = _RUNS.pop(_run_key(root), None)
    if run is not None:
        run.stop(join_timeout=join_timeout)


def submit(
    root: Path,
    host: str,
    event: Mapping[str, object],
    *,
    timeout_ms: int,
) -> Receipt:
    """Send one event to the hot run and return its committed receipt.

    Any timeout, missing pipe or unwritable socket is reported as
    ``instrumentation_failed`` so the host keeps its own native permission.
    """

    if not isinstance(host, str) or not host:
        raise InstrumentationFailed("invalid_payload")
    if not isinstance(event, Mapping):
        raise InstrumentationFailed("invalid_payload")
    if (
        isinstance(timeout_ms, bool)
        or not isinstance(timeout_ms, int)
        or timeout_ms <= 0
    ):
        raise InstrumentationFailed("instrumentation_failed")
    try:
        connection = Client(address_for(root), family=_family())
    except Exception as exc:  # noqa: BLE001 - any connect failure is neutral
        raise InstrumentationFailed("instrumentation_failed") from exc
    try:
        _send(
            connection,
            {"host": host, "event": dict(event)},
        )
        if not connection.poll(timeout_ms / 1000.0):
            raise InstrumentationFailed("instrumentation_failed")
        response = _recv(connection)
    except InstrumentationFailed:
        raise
    except Exception as exc:  # noqa: BLE001
        raise InstrumentationFailed("instrumentation_failed") from exc
    finally:
        try:
            connection.close()
        except OSError:
            pass
    error = response.get("error")
    if isinstance(error, str) and error:
        raise InstrumentationFailed(error)
    body = response.get("body")
    if not isinstance(body, Mapping):
        raise InstrumentationFailed("invalid_response")
    delivery_ids = response.get("delivery_ids")
    written_delivery_ids: tuple[str, ...] | None = None
    if "written_delivery_ids" in response:
        written_ids = response.get("written_delivery_ids")
        if isinstance(written_ids, (list, tuple)) and all(
            isinstance(item, str) and item for item in written_ids
        ):
            written_delivery_ids = tuple(written_ids)
        else:
            # Malformed explicit field fails closed: confirm nothing.
            written_delivery_ids = ()
    raw_texts = response.get("delivery_texts")
    delivery_texts: dict[str, str] | None = None
    if isinstance(raw_texts, Mapping) and all(
        isinstance(key, str)
        and key
        and isinstance(value, str)
        and value
        for key, value in raw_texts.items()
    ):
        delivery_texts = {key: value for key, value in raw_texts.items()}
    return Receipt(
        seq=int(response.get("seq") or 0),
        body=dict(body),
        delivery_ids=tuple(
            item
            for item in (delivery_ids or ())
            if isinstance(item, str)
        ),
        written_delivery_ids=written_delivery_ids,
        delivery_texts=delivery_texts,
    )


def observe_usage(
    ledger: TrajectoryLedger,
    *,
    host: str,
    version: str,
    payload: Mapping[str, object],
    meta: AttemptMeta,
) -> str:
    """Forward one bound-runner usage observation to C12 exactly once."""

    if not isinstance(ledger, TrajectoryLedger):
        raise ValueError("invalid_ledger")
    if not isinstance(meta, AttemptMeta):
        raise ValueError("invalid_attempt_meta")
    if not isinstance(payload, Mapping):
        raise ValueError("invalid_payload")
    return ingest_attempt(
        ledger,
        host=str(host),
        version=str(version),
        payload=dict(payload),
        meta=meta,
    )
