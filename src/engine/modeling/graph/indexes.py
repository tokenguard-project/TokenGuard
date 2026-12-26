"""Position-ordered indexes over the observed direct-agent events.

The indexes store what later graph judgements reuse: every access to a
resource, one run per agent, and the events that change what an agent can see.
Positions are indexes into the builder's ``observed_events`` list.  This module
depends on the standard library only so the records stay independent from the
readers that fill them.
"""

from __future__ import annotations

import bisect
from dataclasses import dataclass, field
from typing import Any


@dataclass
class ResourceAccess:
    """One recorded access to one resource."""

    call_id: str
    request_at: int
    agent_run: str
    kind: str
    resource_key: str
    key_evidence: str
    requested_range: Any
    write_effect: str | None
    write_evidence: str | None


def _before(items: list, cutoff: int | None, field: str) -> list:
    """The prefix of *items* whose *field* is before *cutoff*."""
    if cutoff is None:
        return list(items)
    end = bisect.bisect_left(items, cutoff, key=lambda item: getattr(item, field))
    return items[:end]


class ResourceIndex:
    """Per-resource access tables, each kept in event order."""

    def __init__(self) -> None:
        self._by_key: dict[str, list[ResourceAccess]] = {}
        self._unkeyed: list[ResourceAccess] = []
        self._writes: list[ResourceAccess] = []
        self._by_call: dict[str, list[ResourceAccess]] = {}
        self._aliases: dict[str, list[ResourceAccess]] = {}

    def add(self, access: ResourceAccess) -> None:
        if access.resource_key:
            self._by_key.setdefault(access.resource_key, []).append(access)
        elif access.kind == "write":
            self._unkeyed.append(access)
        if access.kind == "write":
            self._writes.append(access)
        self._by_call.setdefault(access.call_id, []).append(access)

    def accesses(self, resource_key: str, before: int | None = None) -> list[ResourceAccess]:
        found = _before(self._by_key.get(resource_key, ()), before, "request_at")
        aliases = self._aliases.get(resource_key)
        if aliases:
            found = list(found)
            found.extend(_before(aliases, before, "request_at"))
            found.sort(key=lambda item: item.request_at)
        return found

    def add_alias(self, resource_key: str, access: ResourceAccess) -> None:
        """An alternate lookup key, without changing the graph's actual accesses."""
        if resource_key != access.resource_key:
            self._aliases.setdefault(resource_key, []).append(access)

    def previous(self, resource_key: str, before: int) -> ResourceAccess | None:
        items = self._by_key.get(resource_key, ())
        end = bisect.bisect_left(items, before, key=lambda item: item.request_at)
        return items[end - 1] if end else None

    def unkeyed(self, before: int | None = None) -> list[ResourceAccess]:
        return _before(self._unkeyed, before, "request_at")

    def writes(self, before: int | None = None) -> list[ResourceAccess]:
        """Every write access before *before*, in event order."""
        return _before(self._writes, before, "request_at")

    def of_call(self, call_id: str) -> list[ResourceAccess]:
        return list(self._by_call.get(call_id, ()))


@dataclass
class AgentRun:
    """One agent run and the nodes observed inside it."""

    run_id: str
    spawn_call: str | None
    parent_run: str | None
    members: list[str] = field(default_factory=list)
    binding_evidence: str | None = None
    complete: bool = False


def _spawn_call(run_id: str) -> str | None:
    """The derived call a subagent run id encodes, if any."""
    if "::sub::" in run_id:
        return run_id.rsplit("::sub::", 1)[-1]
    return None


class AgentRunIndex:
    """One record per ``agent_run``, in first-seen order."""

    def __init__(self) -> None:
        self._runs: dict[str, AgentRun] = {}
        self._members: dict[str, set[str]] = {}

    def touch(self, run_id: str, node_id: str) -> AgentRun:
        run = self._runs.get(run_id)
        if run is None:
            spawn = _spawn_call(run_id)
            run = AgentRun(
                run_id=run_id,
                spawn_call=spawn,
                parent_run=None,
                binding_evidence="run_id" if spawn is not None else None,
                complete=run_id == "main",
            )
            self._runs[run_id] = run
            self._members[run_id] = set()
        if node_id and node_id not in self._members[run_id]:
            self._members[run_id].add(node_id)
            run.members.append(node_id)
        return run

    def get(self, run_id: str) -> AgentRun | None:
        return self._runs.get(run_id)

    def runs(self) -> list[AgentRun]:
        return list(self._runs.values())


@dataclass(frozen=True)
class RunEvent:
    """One indexed event; ``call_ids`` stays empty when no call can be proven."""

    position: int
    kind: str
    agent_run: str
    call_ids: tuple[str, ...]
    event_id: str


class EventIndex:
    """Events kept per kind, each list in event order."""

    def __init__(self) -> None:
        self._all: list[RunEvent] = []
        self._by_kind: dict[str, list[RunEvent]] = {}

    def add(self, item: RunEvent) -> None:
        self._all.append(item)
        self._by_kind.setdefault(item.kind, []).append(item)

    def events(
        self,
        kinds: str | tuple[str, ...] | list[str] | None = None,
        before: int | None = None,
        agent_run: str | None = None,
    ) -> list[RunEvent]:
        if kinds is None:
            found = _before(self._all, before, "position")
        else:
            wanted = (kinds,) if isinstance(kinds, str) else tuple(kinds)
            found = []
            for kind in wanted:
                found.extend(_before(self._by_kind.get(kind, ()), before, "position"))
            found.sort(key=lambda item: item.position)
        if agent_run is not None:
            found = [item for item in found if item.agent_run == agent_run]
        return found
