"""Project provider-specific usage payloads onto RQ4 physical attempts.

Only explicit runner-supplied, redacted payloads are accepted.  This module
never scans session storage, never reads raw conversation content, and keeps
only token counts plus non-sensitive attribution evidence.

Locked host/version contracts (J7 mapping rows):

* claude 2.1.335.0: message.usage reports input_tokens,
  cache_read_input_tokens, cache_creation_input_tokens and output_tokens as
  separate columns.  Thinking tokens are already inside the output column.
  A 5m/1h cache-creation breakdown, when present, must sum to
  cache_creation_input_tokens; if the breakdown exists but the total is
  absent the sum becomes the write column.
* codex 0.160.0 / 0.171.0: usage reports inclusive input_tokens plus
  cached_input_tokens, cache_write_input_tokens and output_tokens.
  reasoning_output_tokens must not exceed output and is already inside
  output; total_tokens (when reported) must equal input + output.  A
  last-token-only fallback is used solely when the payload explicitly proves
  it is incremental and no main usage stream is present.  A missing write
  column stays unknown and is never defaulted to not-applicable.
* opencode 2.1.2: data.tokens reports input, nested cache.read / cache.write
  and output; reasoning is folded into output exactly once.  An absent column
  is unknown, never a reported zero.  A streamed-created span is only kept
  for that attempt.
* dsh 0.2.3-alpha.3: data.usage reports separate inputTokens /
  cacheReadTokens / cacheWriteTokens / outputTokens; reasoningTokens are
  already inside outputTokens and totalTokens (when reported) must equal
  their sum.  Only origin == "subagent" counts as a sub-agent attempt.

Host names are canonicalized through harness_identity before cumulative
detection, projection and attribution, so the confirmed ``claude_code`` alias
and the canonical ``claude`` name describe one physical attempt.  Versions are
still matched exactly: an alias never widens the locked version set.

Unsupported hosts/versions, missing association ids, capability/value
contradictions, totals that exceed their components, and same-revision
conflicts are isolated through ingest_attempt: no billable attempt id is
fabricated and the reason is appended to ledger.usage_issues.  Cumulative
snapshots and duplicate projections are cross-checked only and never added
again.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

from src.engine.agent_adapters.harness_identity import (
    canonical_harness_name,
    supports_harness_version,
)
from src.engine.modeling.metrics.rq4_accounting import (
    RawUsageRecord,
    TrajectoryLedger,
    UsageRole,
    make_attempt_id,
    normalize_usage,
)

__all__ = [
    "AttemptMeta",
    "UsageInputError",
    "ingest_attempt",
    "open_pending_attempts",
    "parse_attempt",
    "register_pending_attempt",
]

_LETTERS = frozenset({"I", "R", "W", "O", "T"})
_STATUSES = frozenset({"ok", "error", "timeout", "unknown"})
_ROLE_BY_ORIGIN: dict[str, UsageRole] = {
    "main": UsageRole.MAIN_AGENT,
    "subagent": UsageRole.SUBAGENT,
    "title": UsageRole.TITLE,
    "compaction": UsageRole.COMPACTION,
}


class UsageInputError(ValueError):
    """A rejected provider input carrying a stable issue code."""

    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


@dataclass(frozen=True)
class AttemptMeta:
    """Runner-supplied identity and evidence for one physical attempt.

    present / not_applicable use the letters I, R, W, O and T for input,
    cache read, cache write, output and reasoning (thinking) respectively.
    They must be disjoint.  A source column that is neither present nor
    contractually not applicable stays unknown.
    """

    run_id: str
    actor_id: str
    request_id: str
    attempt_no: int
    role: UsageRole
    model_id: str
    price_version: str
    revision: int
    status: Literal["ok", "error", "timeout", "unknown"]
    source: str
    present: frozenset[str]
    not_applicable: frozenset[str] = frozenset()
    latency_ms: float | None = None
    lifecycle: Literal["pending", "terminal"] = "terminal"
    ttl_bucket: str | None = None
    prefix_hash: str | None = None
    provider_request_id: str | None = None
    retry_of: str | None = None
    model_revision: str | None = None
    route: str | None = None
    started_at: float | None = None
    ended_at: float | None = None


def _lookup(payload: Mapping[str, object], *path: str) -> object:
    node: object = payload
    for key in path:
        if not isinstance(node, Mapping) or key not in node:
            return None
        node = node[key]
    return node


def _mapping(value: object) -> Mapping[str, object]:
    return value if isinstance(value, Mapping) else {}


def _count(value: object, code: str) -> int | None:
    if value is None:
        return None
    if type(value) is not int or value < 0:
        raise UsageInputError(code)
    return value


def _project_claude(
    payload: Mapping[str, object],
) -> tuple[dict[str, int | None], bool]:
    usage = _lookup(payload, "message", "usage")
    if not isinstance(usage, Mapping):
        usage = _lookup(payload, "usage")
    usage = _mapping(usage)
    values: dict[str, int | None] = {
        "I": _count(usage.get("input_tokens"), "input_not_positive_integer"),
        "R": _count(
            usage.get("cache_read_input_tokens"),
            "cache_read_not_positive_integer",
        ),
        "W": _count(
            usage.get("cache_creation_input_tokens"),
            "cache_write_not_positive_integer",
        ),
        "O": _count(
            usage.get("output_tokens"), "output_not_positive_integer"
        ),
    }
    breakdown = usage.get("cache_creation")
    if isinstance(breakdown, Mapping):
        five_minute = _count(
            breakdown.get("ephemeral_5m_input_tokens"),
            "cache_write_detail_invalid",
        )
        one_hour = _count(
            breakdown.get("ephemeral_1h_input_tokens"),
            "cache_write_detail_invalid",
        )
        if five_minute is not None and one_hour is not None:
            split_total = five_minute + one_hour
            if values["W"] is None:
                values["W"] = split_total
            elif values["W"] != split_total:
                raise UsageInputError("cache_write_detail_mismatch")
    return values, False


def _project_codex(
    payload: Mapping[str, object],
) -> tuple[dict[str, int | None], bool]:
    usage = _lookup(payload, "usage")
    if not isinstance(usage, Mapping) or not usage:
        total_usage = _lookup(payload, "info", "total_token_usage")
        if isinstance(total_usage, Mapping):
            usage = total_usage
        else:
            last_usage = _lookup(payload, "info", "last_token_usage")
            info = _lookup(payload, "info")
            if (
                isinstance(last_usage, Mapping)
                and isinstance(info, Mapping)
                and info.get("incremental") is True
            ):
                usage = last_usage
            else:
                usage = {}
    values: dict[str, int | None] = {
        "I": _count(usage.get("input_tokens"), "input_not_positive_integer"),
        "R": _count(
            usage.get("cached_input_tokens"),
            "cache_read_not_positive_integer",
        ),
        "W": _count(
            usage.get("cache_write_input_tokens"),
            "cache_write_not_positive_integer",
        ),
        "O": _count(
            usage.get("output_tokens"), "output_not_positive_integer"
        ),
    }
    reasoning = _count(
        usage.get("reasoning_output_tokens"),
        "reasoning_not_positive_integer",
    )
    if (
        reasoning is not None
        and values["O"] is not None
        and reasoning > values["O"]
    ):
        raise UsageInputError("reasoning_exceeds_output")
    total = _count(usage.get("total_tokens"), "total_not_positive_integer")
    if (
        total is not None
        and values["I"] is not None
        and values["O"] is not None
        and total != values["I"] + values["O"]
    ):
        raise UsageInputError("total_tokens_mismatch")
    return values, True


def _project_opencode(
    payload: Mapping[str, object],
) -> tuple[dict[str, int | None], bool]:
    tokens = _lookup(payload, "data", "tokens")
    if not isinstance(tokens, Mapping):
        tokens = _lookup(payload, "tokens")
    tokens = _mapping(tokens)
    cache = _mapping(tokens.get("cache"))
    output = _count(tokens.get("output"), "output_not_positive_integer")
    reasoning = _count(
        tokens.get("reasoning"), "reasoning_not_positive_integer"
    )
    combined_output = None if output is None else output + (reasoning or 0)
    values: dict[str, int | None] = {
        "I": _count(tokens.get("input"), "input_not_positive_integer"),
        "R": _count(cache.get("read"), "cache_read_not_positive_integer"),
        "W": _count(cache.get("write"), "cache_write_not_positive_integer"),
        "O": combined_output,
    }
    streamed = _lookup(payload, "data", "time", "streamed")
    created = _lookup(payload, "data", "time", "created")
    if (
        isinstance(streamed, (int, float))
        and not isinstance(streamed, bool)
        and isinstance(created, (int, float))
        and not isinstance(created, bool)
    ):
        span = float(streamed) - float(created)
        if not math.isfinite(span) or span < 0:
            raise UsageInputError("duration_invalid")
    return values, False


def _project_dsh(
    payload: Mapping[str, object],
) -> tuple[dict[str, int | None], bool]:
    usage = _lookup(payload, "data", "usage")
    if not isinstance(usage, Mapping):
        usage = _lookup(payload, "usage")
    usage = _mapping(usage)
    values: dict[str, int | None] = {
        "I": _count(usage.get("inputTokens"), "input_not_positive_integer"),
        "R": _count(
            usage.get("cacheReadTokens"), "cache_read_not_positive_integer"
        ),
        "W": _count(
            usage.get("cacheWriteTokens"), "cache_write_not_positive_integer"
        ),
        "O": _count(
            usage.get("outputTokens"), "output_not_positive_integer"
        ),
    }
    total = _count(usage.get("totalTokens"), "total_not_positive_integer")
    if total is not None and all(
        values[letter] is not None for letter in "IRWO"
    ):
        computed = sum(
            value for value in values.values() if value is not None
        )
        if total != computed:
            raise UsageInputError("total_tokens_mismatch")
    return values, False


_PROJECTORS = {
    "claude": _project_claude,
    "codex": _project_codex,
    "opencode": _project_opencode,
    "dsh": _project_dsh,
}


def _origin(payload: Mapping[str, object]) -> object:
    origin = _lookup(payload, "origin")
    if origin is None:
        origin = _lookup(payload, "data", "origin")
    return origin


def _reasoning_tokens(
    host: str, payload: Mapping[str, object]
) -> int | None:
    if host == "claude":
        usage = _mapping(_lookup(payload, "message", "usage"))
        return _count(
            usage.get("thinking_tokens"), "reasoning_not_positive_integer"
        )
    if host == "codex":
        usage = _mapping(_lookup(payload, "usage"))
        return _count(
            usage.get("reasoning_output_tokens"),
            "reasoning_not_positive_integer",
        )
    if host == "opencode":
        tokens = _mapping(_lookup(payload, "data", "tokens"))
        return _count(
            tokens.get("reasoning"), "reasoning_not_positive_integer"
        )
    usage = _mapping(_lookup(payload, "data", "usage"))
    return _count(
        usage.get("reasoningTokens"), "reasoning_not_positive_integer"
    )


def _validate_meta(meta: AttemptMeta) -> None:
    for name in ("run_id", "actor_id", "request_id"):
        value = getattr(meta, name)
        if not isinstance(value, str) or not value:
            raise UsageInputError("missing_association_id")
    if type(meta.attempt_no) is not int or meta.attempt_no < 1:
        raise UsageInputError("attempt_no_invalid")
    if type(meta.revision) is not int or meta.revision < 0:
        raise UsageInputError("revision_invalid")
    if not isinstance(meta.role, UsageRole):
        raise UsageInputError("role_invalid")
    if not isinstance(meta.status, str) or meta.status not in _STATUSES:
        raise UsageInputError("status_invalid")
    if not isinstance(meta.present, frozenset) or not (
        meta.present <= _LETTERS
    ):
        raise UsageInputError("presence_letter_unknown")
    if not isinstance(meta.not_applicable, frozenset) or not (
        meta.not_applicable <= _LETTERS
    ):
        raise UsageInputError("presence_letter_unknown")
    if meta.present & meta.not_applicable:
        raise UsageInputError("presence_conflict")
    if meta.latency_ms is not None:
        latency = meta.latency_ms
        if (
            isinstance(latency, bool)
            or not isinstance(latency, (int, float))
            or not math.isfinite(latency)
            or latency < 0
        ):
            raise UsageInputError("latency_invalid")
    if meta.lifecycle not in ("pending", "terminal"):
        raise UsageInputError("lifecycle_invalid")
    if meta.lifecycle == "pending" and meta.status != "unknown":
        raise UsageInputError("lifecycle_status_conflict")
    for field_name in (
        "ttl_bucket",
        "prefix_hash",
        "provider_request_id",
        "retry_of",
        "model_revision",
        "route",
    ):
        value = getattr(meta, field_name)
        if value is not None and (not isinstance(value, str) or not value):
            raise UsageInputError("metadata_invalid")
    for ts_name in ("started_at", "ended_at"):
        ts_val = getattr(meta, ts_name)
        if ts_val is not None and (
            isinstance(ts_val, bool)
            or not isinstance(ts_val, (int, float))
            or not math.isfinite(ts_val)
            or ts_val < 0
        ):
            raise UsageInputError("timestamp_invalid")
    if (
        meta.started_at is not None
        and meta.ended_at is not None
        and float(meta.ended_at) < float(meta.started_at)
    ):
        raise UsageInputError("timestamp_invalid")


def _validate_role_origin(
    host: str, payload: Mapping[str, object], meta: AttemptMeta
) -> None:
    if host != "dsh":
        return
    origin = _origin(payload)
    if not isinstance(origin, str):
        return
    expected = _ROLE_BY_ORIGIN.get(origin)
    if expected is not None and meta.role is not expected:
        raise UsageInputError("role_origin_conflict")


def _build_record(
    values: dict[str, int | None],
    inclusive: bool,
    meta: AttemptMeta,
) -> RawUsageRecord:
    for letter in "IRWO":
        raw = values.get(letter)
        if letter in meta.not_applicable:
            if raw not in (None, 0):
                raise UsageInputError("capability_value_conflict")
            values[letter] = 0 if letter in ("I", "O") else None
        elif letter in meta.present:
            if raw is None:
                raise UsageInputError("present_value_missing")
        else:
            values[letter] = None
    return RawUsageRecord(
        role=meta.role,
        model_id=meta.model_id,
        attempt_id=make_attempt_id(
            meta.run_id, meta.actor_id, meta.request_id, meta.attempt_no
        ),
        status=meta.status,
        input_tokens=values["I"],
        output_tokens=values["O"],
        cache_read_tokens=values["R"],
        cache_write_tokens=values["W"],
        input_includes_cache=inclusive,
        latency_ms=meta.latency_ms,
        price_version=meta.price_version,
        read_applicable="R" not in meta.not_applicable,
        write_applicable="W" not in meta.not_applicable,
    )


def parse_attempt(
    *,
    host: str,
    version: str,
    payload: Mapping[str, object],
    meta: AttemptMeta,
) -> RawUsageRecord:
    """Project one provider payload into a validated raw attempt record.

    Raises UsageInputError for unknown host/version, missing association ids,
    presence/contract contradictions, negative or malformed counts, and host
    totals that exceed their components.
    """
    canonical = canonical_harness_name(host)
    if canonical is None or not supports_harness_version(canonical, version):
        raise UsageInputError("unknown_host_version")
    _validate_meta(meta)
    _validate_role_origin(canonical, payload, meta)
    values, inclusive = _PROJECTORS[canonical](payload)
    record = _build_record(values, inclusive, meta)
    try:
        normalize_usage(record)
    except ValueError as exc:
        raise UsageInputError(str(exc) or "usage_contradiction") from exc
    return record


def _is_cumulative(host: str, payload: Mapping[str, object]) -> bool:
    if payload.get("cumulative") is True:
        return True
    if host == "codex":
        return isinstance(
            _lookup(payload, "info", "total_token_usage"), Mapping
        )
    if host == "dsh":
        return payload.get("usageSnapshot") == "cumulative"
    return False


def _attempt_details(
    host: str, payload: Mapping[str, object], meta: AttemptMeta
) -> dict[str, object]:
    details: dict[str, object] = {
        "host": host,
        "source": meta.source,
        "role": meta.role.value,
        "status": meta.status,
        "lifecycle": meta.lifecycle,
        "revision": meta.revision,
        "attempt_no": meta.attempt_no,
        "model_id": meta.model_id,
        "price_version": meta.price_version,
        "present": tuple(sorted(meta.present)),
        "not_applicable": tuple(sorted(meta.not_applicable)),
    }
    if meta.lifecycle == "terminal":
        details["terminal_status"] = meta.status
    for field_name in (
        "ttl_bucket",
        "prefix_hash",
        "provider_request_id",
        "retry_of",
        "model_revision",
        "route",
    ):
        value = getattr(meta, field_name)
        if value is not None:
            details[field_name] = value
    if meta.started_at is not None:
        details["started_at"] = float(meta.started_at)
    if meta.ended_at is not None:
        details["ended_at"] = float(meta.ended_at)
    if meta.latency_ms is not None:
        details["latency_ms"] = float(meta.latency_ms)
    reasoning = _reasoning_tokens(host, payload)
    if reasoning is not None:
        details["reasoning_tokens"] = reasoning
    origin = _origin(payload)
    if isinstance(origin, str) and origin:
        details["origin"] = origin
    parent = _lookup(payload, "parent_id")
    if parent is None:
        parent = _lookup(payload, "data", "parentId")
    if isinstance(parent, str) and parent:
        details["parent_id"] = parent
    ttl = _lookup(payload, "cache_ttl_seconds")
    if ttl is None:
        ttl = _lookup(payload, "data", "ttlSeconds")
    if (
        isinstance(ttl, (int, float))
        and not isinstance(ttl, bool)
        and math.isfinite(ttl)
        and ttl >= 0
    ):
        details["ttl_seconds"] = ttl
    streamed = _lookup(payload, "data", "time", "streamed")
    created = _lookup(payload, "data", "time", "created")
    if (
        isinstance(streamed, (int, float))
        and not isinstance(streamed, bool)
        and isinstance(created, (int, float))
        and not isinstance(created, bool)
    ):
        details["stream_ms"] = float(streamed) - float(created)
    return details


def _existing_record(
    ledger: TrajectoryLedger, attempt_id: str
) -> RawUsageRecord | None:
    for record in ledger.raw_usages:
        if record.attempt_id == attempt_id:
            return record
    return None


def ingest_attempt(
    ledger: TrajectoryLedger,
    *,
    host: str,
    version: str,
    payload: Mapping[str, object],
    meta: AttemptMeta,
) -> str:
    """Project and merge one physical attempt, returning its ledger status.

    A cumulative snapshot or an identical duplicate projection is only
    cross-checked (crosscheck).  Isolated inputs append (request_key, reason)
    to ledger.usage_issues and return invalid; no billable attempt is
    fabricated, so an unresolved issue keeps the net total incomplete for
    later blocks.  When no request id is available the redacted source
    sequence is used only as a diagnostic key.
    """
    request_key = meta.request_id or meta.source or "<unknown>"
    canonical = canonical_harness_name(host)
    try:
        _validate_meta(meta)
        if canonical is None or not supports_harness_version(
            canonical, version
        ):
            raise UsageInputError("unknown_host_version")
    except UsageInputError as exc:
        ledger.usage_issues.append((request_key, exc.code))
        return "invalid"

    attempt_id = make_attempt_id(
        meta.run_id, meta.actor_id, meta.request_id, meta.attempt_no
    )
    if _is_cumulative(canonical, payload):
        existing = _existing_record(ledger, attempt_id)
        if existing is None:
            ledger.usage_issues.append(
                (request_key, "cumulative_without_base")
            )
            return "invalid"
        try:
            values, inclusive = _PROJECTORS[canonical](payload)
            _validate_role_origin(canonical, payload, meta)
            snapshot = _build_record(values, inclusive, meta)
            snapshot_usage = normalize_usage(snapshot)
        except (UsageInputError, ValueError) as exc:
            code = (
                getattr(exc, "code", None)
                or str(exc)
                or "usage_contradiction"
            )
            ledger.usage_issues.append((request_key, code))
            return "invalid"
        existing_usage = normalize_usage(existing)
        details = ledger.attempt_details.setdefault(
            attempt_id, _attempt_details(canonical, payload, meta)
        )
        if (
            snapshot_usage.total_tokens < existing_usage.total_tokens
            or payload.get("reset") is True
        ):
            ledger.usage_issues.append((request_key, "snapshot_reset"))
            details["snapshot_reset"] = True
        elif snapshot_usage.total_tokens != existing_usage.total_tokens:
            details["cumulative_delta_tokens"] = (
                snapshot_usage.total_tokens - existing_usage.total_tokens
            )
        return "crosscheck"

    try:
        record = parse_attempt(
            host=canonical, version=version, payload=payload, meta=meta
        )
    except (UsageInputError, ValueError) as exc:
        code = getattr(exc, "code", None) or str(exc) or "usage_contradiction"
        ledger.usage_issues.append((request_key, code))
        return "invalid"

    try:
        outcome = ledger.record_usage(record, revision=meta.revision)
    except (UsageInputError, ValueError) as exc:
        code = getattr(exc, "code", None) or str(exc) or "usage_conflict"
        ledger.usage_issues.append((request_key, code))
        return "invalid"

    if outcome in ("inserted", "updated"):
        existing_details = ledger.attempt_details.get(attempt_id)
        merged = (
            dict(existing_details)
            if isinstance(existing_details, Mapping)
            else {}
        )
        merged.update(_attempt_details(canonical, payload, meta))
        ledger.attempt_details[attempt_id] = merged
    if outcome == "duplicate":
        return "crosscheck"
    return outcome


def register_pending_attempt(
    ledger: TrajectoryLedger,
    *,
    host: str,
    version: str,
    meta: AttemptMeta,
) -> str:
    """Pre-register one in-flight physical attempt at ``revision=0``.

    Leaves ``ledger.usage_issues`` untouched on valid registrations while
    keeping usage unknown and costs ``None`` until terminal settlement
    replaces the placeholder in place.
    """
    request_key = meta.request_id or meta.source or "<unknown>"
    canonical = canonical_harness_name(host)
    try:
        _validate_meta(meta)
        if canonical is None or not supports_harness_version(
            canonical, version
        ):
            raise UsageInputError("unknown_host_version")
        if meta.lifecycle != "pending":
            raise UsageInputError("lifecycle_invalid")
        if meta.revision != 0:
            raise UsageInputError("revision_invalid")
        if meta.present:
            raise UsageInputError("presence_conflict")
    except UsageInputError as exc:
        ledger.usage_issues.append((request_key, exc.code))
        return "invalid"

    attempt_id = make_attempt_id(
        meta.run_id, meta.actor_id, meta.request_id, meta.attempt_no
    )
    record = RawUsageRecord(
        role=meta.role,
        model_id=meta.model_id,
        attempt_id=attempt_id,
        status="unknown",
        input_tokens=None,
        output_tokens=None,
        cache_read_tokens=None,
        cache_write_tokens=None,
        latency_ms=meta.latency_ms,
        price_version=meta.price_version,
        read_applicable="R" not in meta.not_applicable,
        write_applicable="W" not in meta.not_applicable,
    )
    try:
        outcome = ledger.record_usage(record, revision=0)
    except (UsageInputError, ValueError) as exc:
        code = getattr(exc, "code", None) or str(exc) or "usage_conflict"
        ledger.usage_issues.append((request_key, code))
        return "invalid"

    if outcome in ("inserted", "updated"):
        existing_details = ledger.attempt_details.get(attempt_id)
        merged = (
            dict(existing_details)
            if isinstance(existing_details, Mapping)
            else {}
        )
        merged.update(_attempt_details(canonical, {}, meta))
        ledger.attempt_details[attempt_id] = merged
    if outcome == "duplicate":
        return "crosscheck"
    return outcome


def open_pending_attempts(ledger: TrajectoryLedger) -> tuple[str, ...]:
    """Return attempt ids currently in unresolved ``pending`` lifecycle."""
    return tuple(
        attempt_id
        for attempt_id, details in ledger.attempt_details.items()
        if isinstance(details, Mapping)
        and details.get("lifecycle") == "pending"
    )
