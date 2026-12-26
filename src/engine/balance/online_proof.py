"""Dependency-aware online proof invalidation (C23).

A balance deny is only reusable while the facts it was based on still hold.
This module keeps an *independent* index of which resource each candidate
consumes and which resources it was produced from, so a write can expire
exactly the proofs that depend on it instead of every candidate.

The contract is deliberately conservative:

* only a confirmed dependency list is trusted (``link(..., complete=True)``);
  an incomplete list or an unlinked upstream node abstains;
* a mutation is compared by path segments, never by raw string prefix, so a
  sibling such as ``/repo/src2`` never invalidates a watch on ``/repo/src``;
* a reservation that has not settled blocks a snapshot until it does, and an
  unknown execution stays uncertain until an authoritative result arrives;
* a global fence advances only for a coverage loss, an unknown-scope write or
  a restart gap, and is carried inside every :class:`Stamp`;
* a snapshot is a deterministic, topologically ordered version vector, so two
  identical facts produce the same stamp and no work is repeated.

The index is intentionally standalone: it never reads a workspace, never calls
a host, and shares no mutable state with the detection graph or the frozen
offline replay.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from dataclasses import dataclass, replace
from types import MappingProxyType

from src.engine.balance.followup import Platform
from src.engine.balance.safety import (
    CandidateContract,
    SafetyDecision,
    SafetyState,
    evaluate_safety_rules,
)
from src.engine.modeling.observation.records import PendingCall

__all__ = [
    "Facts",
    "GateResult",
    "PreProof",
    "ProofIndex",
    "Scope",
    "Stamp",
    "canonical_request_digest",
]

# The interface-wide alias: facts are always a plain read-only mapping.
Facts = Mapping[str, object]


@dataclass(frozen=True)
class Scope:
    """The host/run/session/actor/generation identity of one proof index.

    The five-field tuple order is fixed across the system.  *version* is the
    build number and *revision* the policy revision; neither is folded into
    the tuple.  *platform* selects path semantics for callers that still need
    it, but the index itself only ever sees already-normalised keys.
    """

    host: str
    run: str
    session: str
    actor: str
    generation: int
    version: str = ""
    revision: str = ""
    platform: Platform = "posix"

    def as_tuple(self) -> tuple[str, str, str, str, int]:
        return (self.host, self.run, self.session, self.actor, self.generation)


@dataclass(frozen=True)
class Stamp:
    """One immutable proof reference for a target.

    ``versions`` is an ordered vector of ``(resource, revision)`` pairs taken
    along the upstream closure.  *epoch* advances on compaction and *fence* on
    a global coverage gap; either difference makes an old reference stale.
    """

    scope: Scope
    epoch: int
    fence: int
    versions: tuple[tuple[str, int], ...]


@dataclass(frozen=True)
class PreProof:
    """One runner-issued substitute reference bound to a real result.

    The proof is a *narrow* object on purpose: it carries only the scope
    fields a substituted action needs (target, selector, operation), the
    producer that supplies the earlier result, the recorded stamp (never a
    fresh snapshot), the canonical digest of the current request, the required
    line ranges and the flags.  ``flags`` is copied into a read-only mapping so
    later caller mutation cannot change an already issued proof.
    """

    attempt_id: str
    target: str
    selector: str
    operation: str
    producer: str
    stamp: Stamp
    request_digest: str
    required: tuple[tuple[int, int], ...]
    source_id: str
    flags: Mapping[str, bool | None]

    def __post_init__(self) -> None:
        if not isinstance(self.flags, Mapping):
            raise TypeError("flags must be a mapping")
        object.__setattr__(
            self, "flags", MappingProxyType(dict(self.flags))
        )
        object.__setattr__(
            self,
            "required",
            tuple(tuple(item) for item in self.required),
        )


@dataclass(frozen=True)
class GateResult:
    """One gate verdict plus the audit evidence behind it.

    ``passed`` means the candidate may enter the strong-action judgment;
    ``False`` with a ``pass:`` or ``shape_missing`` reason withdraws the
    method's restriction instead of authorizing a strong action.
    """

    passed: bool
    reason: str
    replacement_deliverable: bool | None
    ref: str | None
    decision: SafetyDecision | None


_COMMON_TRUE_FLAGS = (
    "authorized",
    "recoverable",
    "effects_safe",
    "unchanged",
    "no_new_diagnostics",
)
_COMMON_FALSE_FLAGS = (
    "explicit_repeat",
    "fresh_required",
    "uncertain_commit",
    "requires_new_effect",
)
_FAILURE_TRUE_FLAGS = (
    "deterministic_failure",
    "direct_feedback",
    "diagnostics_equivalent",
)
_FAILURE_FALSE_FLAGS = ("transient_fault",)
_DELIVERY_FLAGS = ("visible", "transport")
_KNOWN_FLAGS = frozenset(
    _COMMON_TRUE_FLAGS
    + _COMMON_FALSE_FLAGS
    + _FAILURE_TRUE_FLAGS
    + _FAILURE_FALSE_FLAGS
    + _DELIVERY_FLAGS
)

# Request arguments that only select a span of the same result.  They are
# excluded from the semantic digest because r1_gate checks the span itself;
# every other argument (``-vv``, a new test selector, ...) changes the digest.
_SPAN_ARGUMENT_KEYS = frozenset(
    {
        "offset",
        "limit",
        "start_line",
        "end_line",
        "line_start",
        "line_end",
        "range",
        "ranges",
        "lines",
    }
)


class _Abstain(Exception):
    """Internal sentinel: the snapshot cannot be proven."""


_MISSING = object()


def _nonempty_str(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _synthetic_ref(ref: object) -> bool:
    """True for the legacy ``read_res_*`` synthetic reference form."""
    return isinstance(ref, str) and ref.startswith("read_res_")


def _gate_fail(reason: str) -> GateResult:
    return GateResult(
        passed=False,
        reason=reason,
        replacement_deliverable=None,
        ref=None,
        decision=None,
    )


def _flag(
    flags: Mapping[str, bool | None], name: str
) -> bool | None:
    value = flags.get(name, _MISSING)
    if value is _MISSING:
        return None
    return value if isinstance(value, bool) else None


def _common_flag_failure(
    flags: Mapping[str, bool | None],
) -> str | None:
    for name in _COMMON_TRUE_FLAGS:
        value = _flag(flags, name)
        if value is True:
            continue
        return f"pass:{name}" if value is False else f"flag_missing:{name}"
    for name in _COMMON_FALSE_FLAGS:
        value = _flag(flags, name)
        if value is False:
            continue
        return f"pass:{name}" if value is True else f"flag_missing:{name}"
    if _flag(flags, "transient_fault") is True:
        return "pass:transient_fault"
    return None


def _status_flag_failure(
    flags: Mapping[str, bool | None],
    status: str,
    *,
    check_delivery: bool,
) -> str | None:
    if status == "deterministic_failure":
        true_required: tuple[str, ...] = _FAILURE_TRUE_FLAGS
        false_required: tuple[str, ...] = _FAILURE_FALSE_FLAGS
    elif status == "success":
        true_required = ()
        false_required = _FAILURE_FALSE_FLAGS + _FAILURE_TRUE_FLAGS
    else:
        return "producer_status_unknown"
    for name in true_required:
        value = _flag(flags, name)
        if value is True:
            continue
        return f"pass:{name}" if value is False else f"flag_missing:{name}"
    for name in false_required:
        value = _flag(flags, name)
        if value is False:
            continue
        return f"pass:{name}" if value is True else f"flag_missing:{name}"
    if check_delivery:
        for name in _DELIVERY_FLAGS:
            if _flag(flags, name) is None:
                return f"flag_missing:{name}"
    return None


def _normalized_flags(value: object) -> dict[str, bool | None] | None:
    """Accept only the runner's closed flag vocabulary and boolean values."""
    if not isinstance(value, Mapping):
        return None
    normalized: dict[str, bool | None] = {}
    for key, item in value.items():
        if not isinstance(key, str) or key not in _KNOWN_FLAGS:
            return None
        if item is not None and not isinstance(item, bool):
            return None
        normalized[key] = item
    return normalized


def _required_ranges(value: object) -> tuple[tuple[int, int], ...] | None:
    """Validate the required spans: integers, non-negative, low <= high."""
    if not isinstance(value, (list, tuple)):
        return None
    ranges: list[tuple[int, int]] = []
    for item in value:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            return None
        low, high = item
        if not _plain_int(low) or not _plain_int(high):
            return None
        if low < 0 or high < 0 or low > high:
            return None
        ranges.append((int(low), int(high)))
    return tuple(sorted(ranges))


def _parse_range_text(value: str) -> tuple[int, int] | None:
    """Parse a plain ``low-high`` or ``low:high`` inclusive span."""
    text = value.strip()
    if "-" in text:
        parts = text.split("-")
    elif ":" in text:
        parts = text.split(":")
    else:
        return None
    if len(parts) != 2:
        return None
    low_text, high_text = (part.strip() for part in parts)
    if not (low_text.isdigit() and high_text.isdigit()):
        return None
    low, high = int(low_text), int(high_text)
    if low > high:
        return None
    return (low, high)


def _span_values_to_ranges(
    value: object,
) -> tuple[tuple[int, int], ...] | None:
    if isinstance(value, str):
        parsed = _parse_range_text(value)
        return None if parsed is None else (parsed,)
    if isinstance(value, (list, tuple)):
        if (
            len(value) == 2
            and _plain_int(value[0])
            and _plain_int(value[1])
        ):
            return _required_ranges([value])
        return _required_ranges(value)
    return None


def _mapping_span_spec(
    mapping: Mapping[object, object],
) -> tuple[bool, tuple[tuple[int, int], ...] | None]:
    """One mapping's span selectors as merged inclusive ranges.

    Returns ``(False, ())`` when no span key carries a value and
    ``(True, None)`` when a selector is present but cannot be derived
    unambiguously.
    """
    if not any(
        key in mapping and mapping[key] is not None
        for key in _SPAN_ARGUMENT_KEYS
    ):
        return (False, ())

    candidates: list[tuple[tuple[int, int], ...]] = []

    offset = mapping.get("offset")
    limit = mapping.get("limit")
    if offset is not None or limit is not None:
        if not (_plain_int(offset) and _plain_int(limit)):
            return (True, None)
        if offset < 1 or limit <= 0:
            return (True, None)
        candidates.append(((offset, offset + limit - 1),))

    starts = [
        mapping[key]
        for key in ("start_line", "line_start")
        if mapping.get(key) is not None
    ]
    ends = [
        mapping[key]
        for key in ("end_line", "line_end")
        if mapping.get(key) is not None
    ]
    if starts or ends:
        if not starts or not ends:
            return (True, None)
        start = starts[0]
        end = ends[0]
        if any(value != start for value in starts[1:]):
            return (True, None)
        if any(value != end for value in ends[1:]):
            return (True, None)
        if not (_plain_int(start) and _plain_int(end)):
            return (True, None)
        if start < 0 or end < 0 or start > end:
            return (True, None)
        candidates.append(((start, end),))

    for key in ("range", "ranges", "lines"):
        if mapping.get(key) is not None:
            parsed = _span_values_to_ranges(mapping[key])
            if parsed is None:
                return (True, None)
            candidates.append(_merged_ranges(parsed))

    merged = _merged_ranges(candidates[0])
    if any(candidate != merged for candidate in candidates[1:]):
        return (True, None)
    return (True, merged)


def _extract_call_required_ranges(
    call: PendingCall,
) -> tuple[bool, tuple[tuple[int, int], ...] | None]:
    """Derive the inclusive line span carried by a trusted request.

    Returns ``(has_span_args, ranges)``; ``ranges`` is ``None`` whenever a
    span selector is present but cannot be reduced to one exact answer.
    """
    if not isinstance(call, PendingCall):
        return (False, ())
    arguments = call.arguments
    if not isinstance(arguments, Mapping):
        return (False, ())
    specs: list[tuple[tuple[int, int], ...]] = []
    invalid = [False]

    def walk(node: object) -> None:
        if invalid[0]:
            return
        if isinstance(node, Mapping):
            has_spec, spec = _mapping_span_spec(node)
            if has_spec:
                if spec is None:
                    invalid[0] = True
                    return
                specs.append(spec)
            for item in node.values():
                walk(item)
        elif isinstance(node, (list, tuple)):
            for item in node:
                walk(item)

    walk(arguments)
    if invalid[0]:
        return (True, None)
    if not specs:
        return (False, ())
    merged = specs[0]
    if any(spec != merged for spec in specs[1:]):
        return (True, None)
    return (True, merged)


def _span_stripped(value: object) -> object:
    if isinstance(value, Mapping):
        return {
            key: _span_stripped(item)
            for key, item in value.items()
            if key not in _SPAN_ARGUMENT_KEYS
        }
    if isinstance(value, (list, tuple)):
        return [_span_stripped(item) for item in value]
    return value


def canonical_request_digest(call: PendingCall) -> str | None:
    """The canonical bytes of the trusted original request, hashed.

    Span-selecting arguments are removed because they are checked separately
    by the range coverage rule; everything else shapes the result and must be
    identical for two requests to share a substitute.  A request the runner
    could not read completely never produces a digest.
    """
    if not isinstance(call, PendingCall):
        return None
    if call.request_complete is False:
        return None
    if call.argument_status != "valid":
        return None
    payload: object = call.arguments
    if payload is None and isinstance(call.arguments_raw, str):
        payload = call.arguments_raw
    request = {
        "tool": call.tool_name_raw,
        "arguments": _span_stripped(payload),
    }
    try:
        encoded = json.dumps(
            request,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            default=repr,
        )
    except (TypeError, ValueError):
        return None
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _merged_ranges(
    ranges: tuple[tuple[int, int], ...] | list[tuple[int, int]],
) -> tuple[tuple[int, int], ...]:
    """Sort and linearly merge overlapping or adjacent inclusive spans."""
    merged: list[tuple[int, int]] = []
    for low, high in sorted(ranges):
        if merged and low <= merged[-1][1] + 1:
            merged[-1] = (merged[-1][0], max(merged[-1][1], high))
        else:
            merged.append((low, high))
    return tuple(merged)


def _ranges_cover(
    available: tuple[tuple[int, int], ...] | list[tuple[int, int]],
    required: tuple[tuple[int, int], ...],
) -> bool:
    merged = _merged_ranges(available)
    return all(
        any(start <= low and high <= end for start, end in merged)
        for low, high in required
    )



def _plain_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _finite_number(value: object) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def _ranges_are_valid(value: object) -> bool:
    if not isinstance(value, (list, tuple)):
        return False
    for item in value:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            return False
        low, high = item
        if not _plain_int(low) or not _plain_int(high):
            return False
        if low > high:
            return False
    return True


def _inputs_are_valid(value: object) -> bool:
    if not isinstance(value, (list, tuple)):
        return False
    return all(_nonempty_str(item) for item in value)


@dataclass(frozen=True)
class _ResultRecord:
    """One validated result, kept for audit and dependency ordering."""

    target: str
    selector: str
    operation: str
    digest: str
    ref: str
    status: str
    actor: str
    epoch: int
    expires_at: float
    ranges: tuple[tuple[int, int], ...]
    complete: bool
    truncated: bool
    full_target: bool
    inputs: tuple[str, ...]
    input_coverage: bool
    source_id: str
    stamp: "Stamp | None"
    clock: int

    @property
    def trusted(self) -> bool:
        return (
            self.complete
            and not self.truncated
            and self.input_coverage
            and not _synthetic_ref(self.ref)
        )

    def identity_key(self) -> tuple[object, ...]:
        return (
            self.target,
            self.selector,
            self.operation,
            self.digest,
            self.ref,
            self.status,
            self.actor,
            self.epoch,
            self.expires_at,
            self.ranges,
            self.complete,
            self.truncated,
            self.full_target,
            self.inputs,
            self.input_coverage,
            self.source_id,
        )


def _normalize_paths(paths: object) -> frozenset[str] | None:
    """Fold a write set, preserving the None/empty distinction.

    ``None`` means the scope is unknown; an empty set means the caller proved
    that nothing was written.  A bare string is one path.
    """
    if paths is None:
        return None
    if isinstance(paths, str):
        items: tuple[object, ...] = (paths,)
    else:
        try:
            items = tuple(paths)  # type: ignore[arg-type]
        except TypeError:
            return None
    return frozenset(
        path for path in items if isinstance(path, str) and path
    )


def _path_under(child: str, parent: str) -> bool:
    """True when *child* is *parent* or lies below it on a segment boundary."""
    if child == parent:
        return True
    root = parent.rstrip("/")
    if not root:
        return child.startswith("/")
    return child.startswith(root + "/")


def _path_intersects(left: str, right: str) -> bool:
    """Segment-aware overlap in either direction.

    Writing a file below a watched directory must expire the directory's
    proof, and writing the directory must expire its children.  A string
    prefix without a segment boundary (``src`` vs ``src2``) never matches.
    """
    return _path_under(left, right) or _path_under(right, left)


class ProofIndex:
    """Per-scope dependency index for online proof reuse.

    ``budget`` caps how many nodes and edges one snapshot may visit; a graph
    larger than the budget abstains instead of silently truncating.
    """

    def __init__(self, scope: Scope, *, budget: int = 10000) -> None:
        if not isinstance(scope, Scope):
            raise TypeError("scope must be a Scope")
        self._scope = scope
        self._budget = max(1, int(budget))
        # resource -> monotonic revision (initialised at zero by ``link``).
        self._revisions: dict[str, int] = {}
        # target -> the proven set of resources it was produced from.
        self._inputs: dict[str, frozenset[str]] = {}
        # target -> whether ``_inputs[target]`` is a complete list.
        self._complete: dict[str, bool] = {}
        # input resource -> consumers, the reverse edge used for propagation.
        self._consumers: dict[str, set[str]] = {}
        # attempt -> paths it may write (None = unknown scope, set() = none).
        self._pending: dict[str, frozenset[str] | None] = {}
        # attempt -> execution unknown until an authoritative result resolves.
        self._uncertain: dict[str, frozenset[str] | None] = {}
        # attempt -> one terminal state; repeated or weaker results are inert.
        self._terminal: dict[str, str] = {}
        # attempt -> validated result plus the stamp that was current then.
        self._results: dict[str, _ResultRecord] = {}
        # Monotonic-clock generation; a restart invalidates every old expiry.
        self._clock = 0
        self._fence = 0
        self._epoch = 0
        self._gap = False

    # -- dependency edges ---------------------------------------------------

    def link(
        self,
        target: str,
        inputs: frozenset[str],
        *,
        complete: bool,
    ) -> None:
        """Record the proven producers/consumers of *target*.

        Only a confirmed list is trusted.  ``complete=False`` marks the node
        undecidable and advances the fence (coverage loss).  ``complete=True``
        with an empty set is the explicit proof of "no dependencies".  A
        changed list expires the target and everything downstream of it.
        """
        if not isinstance(target, str) or not target:
            return
        deps = frozenset(
            item for item in (inputs or ()) if isinstance(item, str) and item
        )
        existed = target in self._complete
        old = self._inputs.get(target, frozenset())
        old_complete = self._complete.get(target, False)
        if existed and old == deps and old_complete == bool(complete):
            return

        if existed:
            for dropped in old - deps:
                consumers = self._consumers.get(dropped)
                if consumers is not None:
                    consumers.discard(target)
                    if not consumers:
                        self._consumers.pop(dropped, None)
        for dep in deps:
            self._consumers.setdefault(dep, set()).add(target)

        self._inputs[target] = deps
        self._complete[target] = bool(complete)
        self._revisions.setdefault(target, 0)
        for dep in deps:
            self._revisions.setdefault(dep, 0)

        if not complete:
            self._bump_fence()
        if existed:
            # The dependency list changed: expire the node's own proof.  Every
            # downstream stamp includes this revision, so it expires too.
            self._bump(target)

    # -- write reservations -------------------------------------------------

    def reserve(
        self,
        attempt_id: str,
        paths: frozenset[str] | None,
    ) -> None:
        """Register a possible write before its outcome is known.

        ``None`` is an unknown scope and advances the fence; an empty set is
        a proven no-write.  A settled attempt is final, so a late reservation
        is ignored rather than reopening it.
        """
        if not isinstance(attempt_id, str) or not attempt_id:
            return
        if attempt_id in self._terminal:
            return
        normalized = _normalize_paths(paths)
        prior = self._pending.get(attempt_id, _MISSING)
        if prior is _MISSING:
            self._pending[attempt_id] = normalized
            if normalized is None:
                self._bump_fence()
            return
        if prior is None or normalized is None:
            merged: frozenset[str] | None = None
        else:
            merged = prior | normalized
        if merged is None and prior is not None:
            self._bump_fence()
        self._pending[attempt_id] = merged

    def settle(
        self,
        attempt_id: str,
        paths: frozenset[str] | None,
        *,
        executed: bool | None,
    ) -> frozenset[str]:
        """Settle one reserved attempt and return every expired target.

        ``executed=False`` never moves a version.  ``executed=True`` advances
        the revision of every touched resource (a rename therefore carries
        both ends) and propagates along the reverse edges with a visited set,
        so the walk is bounded by V+E.  ``executed=None`` keeps an uncertainty
        marker until an authoritative result arrives, and an unknown scope
        advances the fence and returns every known target.

        Terminal states are idempotent: repeating the same result changes
        nothing, while a stronger counter-evidence (a real write after a
        proven no-write) is applied exactly once.
        """
        if not isinstance(attempt_id, str) or not attempt_id:
            return frozenset()
        reserved = self._pending.pop(attempt_id, _MISSING)
        reported = _normalize_paths(paths)
        if reserved is None:
            # An unknown reservation cannot be narrowed by a later report.
            effective: frozenset[str] | None = None
        elif reported is not None:
            effective = reported
        elif reserved is not _MISSING:
            effective = reserved  # type: ignore[assignment]
        else:
            effective = None
        terminal = self._terminal.get(attempt_id)

        if executed is False:
            self._uncertain.pop(attempt_id, None)
            if terminal != "written":
                self._terminal[attempt_id] = "not_written"
            return frozenset()

        if executed is None:
            if terminal == "written":
                return frozenset()
            self._uncertain[attempt_id] = effective
            self._terminal[attempt_id] = "uncertain"
            if effective is None:
                self._bump_fence()
                return self._all_resources()
            return frozenset(self._touch(effective))

        if terminal == "written":
            self._uncertain.pop(attempt_id, None)
            return frozenset()
        self._uncertain.pop(attempt_id, None)
        self._terminal[attempt_id] = "written"
        if effective is None:
            self._bump_fence()
            return self._all_resources()
        return frozenset(self._apply_write(effective))

    # -- snapshots and references ------------------------------------------

    def snapshot(
        self,
        target: str,
        *,
        exclude_attempt: str | None = None,
    ) -> Stamp | None:
        """Return the ordered upstream version vector, or ``None``.

        Abstains when coverage is missing or incomplete, a dependency cycle
        defeats ordering, another attempt holds an unresolved reservation on
        the closure, the index saw a restart gap, or the closure exceeds the
        budget.  Only ``exclude_attempt``'s own pre-registration is ignored,
        so an attempt may evaluate itself without blocking on itself.
        """
        if self._gap:
            return None
        if not isinstance(target, str) or not target:
            return None

        order: list[str] = []
        state: dict[str, int] = {}
        budget = [0]

        def visit(node: str) -> None:
            mark = state.get(node)
            if mark == 1:
                raise _Abstain  # cycle: no total order
            if mark == 2:
                return
            if self._complete.get(node) is not True:
                raise _Abstain  # incomplete or never linked
            budget[0] += 1
            if budget[0] > self._budget:
                raise _Abstain
            state[node] = 1
            for dep in sorted(self._inputs.get(node, ())):
                budget[0] += 1
                if budget[0] > self._budget:
                    raise _Abstain
                visit(dep)
            state[node] = 2
            order.append(node)

        try:
            visit(target)
        except _Abstain:
            return None

        closure = set(order)
        for attempt, reserved in self._pending.items():
            if attempt == exclude_attempt:
                continue
            if self._reservation_touches(reserved, closure):
                return None
        for attempt, reserved in self._uncertain.items():
            if attempt == exclude_attempt:
                continue
            if self._reservation_touches(reserved, closure):
                return None

        versions = tuple(
            (name, self._revisions.get(name, 0)) for name in order
        )
        return Stamp(
            scope=self._scope,
            epoch=self._epoch,
            fence=self._fence,
            versions=versions,
        )

    def current(
        self,
        target: str,
        stamp: Stamp,
        *,
        exclude_attempt: str | None = None,
    ) -> bool:
        """True only when a fresh snapshot equals *stamp* exactly."""
        if not isinstance(stamp, Stamp):
            return False
        if stamp.scope != self._scope:
            return False
        fresh = self.snapshot(target, exclude_attempt=exclude_attempt)
        return fresh is not None and fresh == stamp

    def compact(self) -> None:
        """Advance the visible epoch so every earlier reference is stale."""
        self._epoch += 1

    def note_restart_gap(self) -> None:
        """Record a restart boundary: no proof from before it is reusable.

        A monotonic ``expires_at`` from before the restart shares no clock
        with the new process, so every stored result is dropped instead of
        being compared across the boundary.
        """
        self._gap = True
        self._bump_fence()
        self._results.clear()
        self._clock += 1

    def record_write(self, paths: frozenset[str]) -> frozenset[str]:
        """Apply an already-known host write and return every expired target.

        This is the synchronous entry the loop uses for a workspace mutation
        that a trusted result reported.  It shares the same propagation as a
        settled write, so both paths expire exactly the same closure.
        """
        normalized = _normalize_paths(paths)
        if not normalized:
            return frozenset()
        return frozenset(self._apply_write(normalized))

    # -- result facts -------------------------------------------------------

    def record_result(
        self,
        attempt_id: str,
        facts: Mapping[str, object] | None,
    ) -> bool:
        """Record one validated result and the stamp current at that moment.

        A result is only trusted when every field is present with the right
        type **and** its dependency/input evidence is complete.  An invalid or
        incomplete fact set still leaves the real execution and write in place
        (the caller settles them first); it simply cannot support a proof, so
        ``False`` is returned.  Re-recording the exact same facts is inert, so
        a replayed result never advances a version twice.
        """
        if not isinstance(attempt_id, str) or not attempt_id:
            return False
        record = self._validated_result(facts)
        if record is None:
            return False
        existing = self._results.get(attempt_id)
        if existing is not None and (
            existing.identity_key() == record.identity_key()
        ):
            return existing.trusted
        if _synthetic_ref(record.ref):
            # A legacy synthetic anchor is never proof evidence; keep an
            # explicit untrusted record so every gate rejects it by reason.
            if existing is not None and existing.trusted:
                return False
            self._results[attempt_id] = replace(
                record, stamp=None, clock=self._clock
            )
            return False

        # The verified inputs are the only dependency edges a result supplies.
        self.link(
            record.target,
            frozenset(record.inputs),
            complete=record.complete,
        )
        stamp = self.snapshot(record.target, exclude_attempt=attempt_id)
        stored = replace(record, stamp=stamp, clock=self._clock)
        self._results[attempt_id] = stored
        return stored.trusted

    def _validated_result(
        self, facts: Mapping[str, object] | None
    ) -> _ResultRecord | None:
        if not isinstance(facts, Mapping):
            return None
        target = facts.get("target")
        selector = facts.get("selector")
        operation = facts.get("operation")
        digest = facts.get("digest")
        ref = facts.get("ref")
        status = facts.get("status")
        actor = facts.get("actor")
        source_id = facts.get("source_id")
        if not (
            _nonempty_str(target)
            and _nonempty_str(selector)
            and _nonempty_str(operation)
            and _nonempty_str(digest)
            and _nonempty_str(ref)
            and isinstance(status, str)
            and status in {"success", "deterministic_failure"}
            and _nonempty_str(actor)
            and _nonempty_str(source_id)
        ):
            return None
        epoch = facts.get("epoch")
        expires_at = facts.get("expires_at")
        complete = facts.get("complete")
        truncated = facts.get("truncated")
        input_coverage = facts.get("input_coverage")
        ranges = facts.get("ranges")
        inputs = facts.get("inputs")
        if not _plain_int(epoch):
            return None
        if not _finite_number(expires_at):
            return None
        if not (
            isinstance(complete, bool)
            and isinstance(truncated, bool)
            and isinstance(input_coverage, bool)
        ):
            return None
        if not _ranges_are_valid(ranges):
            return None
        if not _inputs_are_valid(inputs):
            return None
        full_target_fact = facts.get("full_target", _MISSING)
        if full_target_fact is not _MISSING and not isinstance(
            full_target_fact, bool
        ):
            return None
        result_ranges = tuple(
            (int(low), int(high)) for low, high in ranges
        )
        call = facts.get("call")
        if call is None:
            prod_has_span = False
            prod_ranges: tuple[tuple[int, int], ...] | None = None
        else:
            if not isinstance(call, PendingCall):
                return None
            prod_has_span, prod_ranges = _extract_call_required_ranges(call)
        if prod_has_span:
            if prod_ranges is None:
                return None
            if not _ranges_cover(prod_ranges, result_ranges):
                return None
            full_target = False
        elif full_target_fact is False:
            full_target = False
        else:
            full_target = bool(complete and not truncated)
        return _ResultRecord(
            target=str(target),
            selector=str(selector),
            operation=str(operation),
            digest=str(digest),
            ref=str(ref),
            status=str(status),
            actor=str(actor),
            epoch=int(epoch),
            expires_at=float(expires_at),
            ranges=result_ranges,
            complete=bool(complete),
            truncated=bool(truncated),
            full_target=full_target,
            inputs=tuple(str(item) for item in inputs),
            input_coverage=bool(input_coverage),
            source_id=str(source_id),
            stamp=None,
            clock=self._clock,
        )

    # -- C25: substitute references become R1 evidence ----------------------

    def prepare(
        self,
        attempt_id: str,
        call: PendingCall,
        facts: Facts | None,
    ) -> PreProof | None:
        """Bind a runner-issued substitute to one trusted earlier result.

        Every scope field comes from the runner; the digest is recomputed from
        the canonical bytes of *this* request instead of being trusted.  The
        stamp is the one recorded with the producer, never a fresh snapshot,
        so a write between the result and the retry cannot silently bless the
        substitute.  Missing or stale evidence abstains (``None``) rather than
        falling back to the host.
        """
        if not isinstance(attempt_id, str) or not attempt_id:
            return None
        if not isinstance(call, PendingCall):
            return None
        if not isinstance(facts, Mapping):
            return None
        if call.request_complete is False or call.argument_status != "valid":
            return None
        if self._scope.session and call.trace_id != self._scope.session:
            return None

        target = facts.get("target")
        selector = facts.get("selector")
        operation = facts.get("operation")
        producer = facts.get("producer")
        source_id = facts.get("source_id")
        if not (
            _nonempty_str(target)
            and _nonempty_str(selector)
            and _nonempty_str(operation)
            and _nonempty_str(producer)
            and _nonempty_str(source_id)
        ):
            return None

        required = _required_ranges(facts.get("required"))
        if required is None:
            return None
        flags = _normalized_flags(facts.get("flags"))
        if flags is None:
            return None

        has_span_args, call_ranges = _extract_call_required_ranges(call)
        if has_span_args:
            if call_ranges is None or not required:
                return None
            if _merged_ranges(required) != _merged_ranges(call_ranges):
                return None

        record = self._results.get(producer)
        if record is None or not record.trusted:
            return None
        if (
            record.target != target
            or record.selector != selector
            or record.operation != operation
            or record.source_id != source_id
        ):
            return None
        if record.actor != self._scope.actor or record.epoch != self._epoch:
            return None
        if record.stamp is None or record.stamp.scope != self._scope:
            return None

        digest = canonical_request_digest(call)
        if digest is None or digest != record.digest:
            return None
        if not self.current(
            target, record.stamp, exclude_attempt=attempt_id
        ):
            return None

        return PreProof(
            attempt_id=attempt_id,
            target=target,
            selector=selector,
            operation=operation,
            producer=producer,
            stamp=record.stamp,
            request_digest=digest,
            required=required,
            source_id=source_id,
            flags=flags,
        )

    def common_gate(
        self,
        proof: PreProof | None,
        *,
        is_final_deliverable: bool | None,
    ) -> GateResult:
        """The pre-condition shared by every strong action.

        It proves the producer, the strict target/operation/selector, the
        parameter span, the recorded version, the scope and the absence of a
        competing write.  Any explicit disqualifier withdraws the method's
        restriction (``pass:``); a missing value fails closed.  Failure
        retries additionally need a deterministic, directly observed result
        with equivalent diagnostics; a transient failure always re-runs.
        """
        if not isinstance(proof, PreProof):
            return _gate_fail("proof_missing")
        if is_final_deliverable is True:
            return _gate_fail("final_deliverable")
        if is_final_deliverable is not False:
            return _gate_fail("final_deliverable_unknown")
        normalized_flags = _normalized_flags(proof.flags)
        if normalized_flags is None:
            return _gate_fail("shape_missing")
        validated_required = _required_ranges(proof.required)
        if validated_required is None:
            return _gate_fail("shape_missing")

        common_failure = _common_flag_failure(normalized_flags)
        if common_failure is not None:
            return _gate_fail(common_failure)

        if not _nonempty_str(proof.producer):
            return _gate_fail("producer_unknown")
        record = self._results.get(proof.producer)
        if record is None:
            return _gate_fail("producer_unknown")
        if _synthetic_ref(record.ref):
            return _gate_fail("untrusted_synthetic_ref")
        if not record.trusted:
            return _gate_fail("producer_untrusted")
        if record.target != proof.target:
            return _gate_fail("target_mismatch")
        if record.selector != proof.selector:
            return _gate_fail("selector_mismatch")
        if record.operation != proof.operation:
            return _gate_fail("operation_mismatch")
        if record.source_id != proof.source_id:
            return _gate_fail("source_mismatch")
        if proof.request_digest != record.digest:
            return _gate_fail("pass:request_changed")
        if not isinstance(proof.stamp, Stamp):
            return _gate_fail("stamp_mismatch")
        if (
            proof.stamp.scope != self._scope
            or record.stamp != proof.stamp
        ):
            return _gate_fail("stamp_mismatch")
        if record.actor != self._scope.actor:
            return _gate_fail("actor_mismatch")
        if record.epoch != self._epoch:
            return _gate_fail("epoch_mismatch")
        if not self.current(
            proof.target,
            proof.stamp,
            exclude_attempt=proof.attempt_id,
        ):
            return _gate_fail("stale_proof")

        if validated_required:
            if not _ranges_cover(record.ranges, validated_required):
                return _gate_fail("range_not_covered")
        elif not record.full_target:
            return _gate_fail("range_not_covered")
        elif not record.complete or record.truncated:
            return _gate_fail("producer_incomplete")

        status_failure = _status_flag_failure(
            normalized_flags, record.status, check_delivery=False
        )
        if status_failure is not None:
            return _gate_fail(status_failure)

        return GateResult(
            passed=True,
            reason="common_allowed",
            replacement_deliverable=None,
            ref=None,
            decision=None,
        )

    def r1_gate(
        self,
        proof: PreProof,
        contract: CandidateContract,
        *,
        now: float,
    ) -> GateResult:
        """The online R1 wrapper around the pure safety rules.

        A complete online shape needs a structural, single-target detection
        hit whose target and prior source match the proof, a trusted result
        from the same producer, current actor/epoch visibility, a strictly
        unexpired reference, an explicitly visible transport, and full span
        coverage.  An incomplete shape returns ``shape_missing`` without
        evaluating the rules, so it can never widen the R1 denominator.
        """
        if not isinstance(proof, PreProof) or not isinstance(
            contract, CandidateContract
        ):
            return _gate_fail("shape_missing")
        normalized_flags = _normalized_flags(proof.flags)
        if normalized_flags is None:
            return _gate_fail("shape_missing")
        validated_required = _required_ranges(proof.required)
        if validated_required is None:
            return _gate_fail("shape_missing")

        reference = contract.replacement_ref
        evidence = contract.detection_evidence
        if not _nonempty_str(reference):
            return _gate_fail("shape_missing")
        if _synthetic_ref(reference):
            return _gate_fail("untrusted_synthetic_ref")
        if not _nonempty_str(proof.producer):
            return _gate_fail("shape_missing")
        record = self._results.get(proof.producer)
        if contract.target_id != proof.target:
            return _gate_fail("shape_missing")
        if (
            len(contract.treatment_set) != 1
            or proof.target not in contract.treatment_set
        ):
            return _gate_fail("shape_missing")
        if contract.evidence_level != "structural":
            return _gate_fail("shape_missing")
        if not isinstance(evidence, Mapping):
            return _gate_fail("shape_missing")
        if evidence.get("target") != proof.target:
            return _gate_fail("shape_missing")
        if record is None:
            return _gate_fail("shape_missing")
        if _synthetic_ref(record.ref):
            return _gate_fail("untrusted_synthetic_ref")
        if not record.trusted:
            return _gate_fail("shape_missing")
        if record.ref != reference:
            return _gate_fail("shape_missing")
        if (
            record.target != proof.target
            or record.selector != proof.selector
            or record.operation != proof.operation
            or record.source_id != proof.source_id
        ):
            return _gate_fail("shape_missing")
        if "prior_tool_use_id" in evidence and (
            evidence.get("prior_tool_use_id") != reference
        ):
            return _gate_fail("shape_missing")
        if "source_id" in evidence and (
            evidence.get("source_id") != proof.source_id
        ):
            return _gate_fail("shape_missing")
        if (
            not isinstance(proof.stamp, Stamp)
            or proof.stamp.scope != self._scope
            or record.stamp != proof.stamp
            or proof.request_digest != record.digest
        ):
            return _gate_fail("shape_missing")

        common_failure = _common_flag_failure(normalized_flags)
        if common_failure is not None:
            return _gate_fail(common_failure)
        status_failure = _status_flag_failure(
            normalized_flags, record.status, check_delivery=False
        )
        if status_failure is not None:
            return _gate_fail(status_failure)

        deliverable: bool | None = True
        reason = ""
        for name in _DELIVERY_FLAGS:
            value = _flag(normalized_flags, name)
            if value is True:
                continue
            deliverable = False if value is False else None
            reason = (
                "replacement_unreachable"
                if value is False
                else "replacement_unknown"
            )
            break

        if deliverable is True:
            if record.actor != self._scope.actor or record.epoch != self._epoch:
                deliverable = False
                reason = "replacement_invisible"
            elif not self.current(
                proof.target,
                proof.stamp,
                exclude_attempt=proof.attempt_id,
            ):
                deliverable = False
                reason = "stale_proof"
            elif not (
                record.complete
                and not record.truncated
                and record.input_coverage
            ):
                deliverable = False
                reason = "replacement_incomplete"
            elif not _finite_number(now):
                deliverable = None
                reason = "replacement_unknown"
            elif not now < record.expires_at:
                deliverable = False
                reason = "replacement_expired"
            elif validated_required:
                if not _ranges_cover(record.ranges, validated_required):
                    deliverable = False
                    reason = "range_not_covered"
            elif not record.full_target:
                deliverable = False
                reason = "range_not_covered"

        decision = evaluate_safety_rules(
            contract,
            SafetyState(
                stage="pre_execution",
                replacement_deliverable=deliverable,
            ),
        )
        if deliverable is not True:
            return GateResult(
                passed=False,
                reason=reason,
                replacement_deliverable=deliverable,
                ref=reference,
                decision=decision,
            )
        if (
            decision.allowed is not True
            or decision.rule_id != "R1"
            or decision.r1_gate != "true"
        ):
            return GateResult(
                passed=False,
                reason="not_r1_allowed",
                replacement_deliverable=deliverable,
                ref=reference,
                decision=decision,
            )
        return GateResult(
            passed=True,
            reason="r1_allowed",
            replacement_deliverable=True,
            ref=reference,
            decision=decision,
        )

    def evaluate_single_producer_proof(
        self,
        attempt_id: str,
        call: PendingCall,
        facts: Facts | None,
        contract: CandidateContract,
        *,
        now: float,
        is_final_deliverable: bool | None = False,
    ) -> GateResult:
        """Run prepare, common gate and R1 gate as one audit entry point.

        Only the single producer named by the proof may cover the full
        required span; the first failing gate's verdict and reason return
        unchanged.
        """
        proof = self.prepare(attempt_id, call, facts)
        if proof is None:
            return _gate_fail("proof_missing")
        common = self.common_gate(
            proof, is_final_deliverable=is_final_deliverable
        )
        if not common.passed:
            return common
        return self.r1_gate(proof, contract, now=now)

    # -- internals ----------------------------------------------------------

    def _bump(self, resource: str) -> None:
        self._revisions[resource] = self._revisions.get(resource, 0) + 1

    def _bump_fence(self) -> None:
        self._fence += 1

    def _apply_write(self, paths: frozenset[str]) -> set[str]:
        """Advance touched revisions once and return the expired closure."""
        seeds: set[str] = set()
        for written in paths:
            if not written:
                continue
            self._bump(written)
            seeds.add(written)
            for resource in list(self._revisions):
                if resource != written and _path_intersects(written, resource):
                    self._bump(resource)
                    seeds.add(resource)
        return self._propagate(seeds)

    def _touch(self, paths: frozenset[str]) -> set[str]:
        """Closure that *would* expire, without moving any revision."""
        seeds: set[str] = set()
        for written in paths:
            seeds.add(written)
            for resource in list(self._revisions):
                if resource != written and _path_intersects(written, resource):
                    seeds.add(resource)
        return self._propagate(seeds)

    def _propagate(self, seeds: set[str]) -> set[str]:
        """Walk reverse edges once per node and edge (V+E)."""
        visited: set[str] = set()
        stack = list(seeds)
        while stack:
            node = stack.pop()
            if node in visited:
                continue
            visited.add(node)
            for consumer in self._consumers.get(node, ()):
                if consumer not in visited:
                    stack.append(consumer)
        return visited

    def _all_resources(self) -> frozenset[str]:
        names: set[str] = set(self._revisions)
        names.update(self._inputs)
        names.update(self._complete)
        for consumers in self._consumers.values():
            names.update(consumers)
        return frozenset(names)

    def _reservation_touches(
        self,
        reserved: frozenset[str] | None,
        closure: set[str],
    ) -> bool:
        if reserved is None:
            return bool(closure)
        for written in reserved:
            for resource in closure:
                if _path_intersects(written, resource):
                    return True
        return False
