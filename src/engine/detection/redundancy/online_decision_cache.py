"""In-memory, single-run safe decision cache for online pre-tool judgments.

Reuses the canonical SHA-256 JSON fingerprinting and version-isolation
principles of :mod:`decision_cache` without SQLAlchemy or persistence across
runs, tasks, sessions or actors.  Entries are keyed by the full exact action
identity (never by ``node_id``, a parent directory or a command head) plus the
authorization and workspace state versions that gated the original judgment.
"""

from __future__ import annotations

import copy
import hashlib
import json
import re
import threading
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from typing import Any

_SETTLED_VERDICTS = frozenset({"REDUNDANT", "NOT_REDUNDANT"})
# Only settled success outcomes may ever be cached; everything else is
# rejected even when accompanied by a settled verdict (P0-01).
_SETTLED_OUTCOMES = frozenset({
    "judged",
    "ok",
    "success",
    "completed",
    "settled",
    "cache_hit",
    "recovered",
})
_FAILURE_OUTCOMES = frozenset({
    "timeout",
    "timed_out",
    "error",
    "budget_exhausted",
    "policy_skipped",
    "cannot_decide",
    "fail",
    "failed",
    "failure",
    "abort",
    "aborted",
    "cancel",
    "cancelled",
    "canceled",
    "invalid",
    "skipped",
    "rejected",
    "incomplete",
    "unknown",
    "unverified",
})
_FAILURE_OUTCOME_TOKENS = (
    "timeout",
    "error",
    "budget_exhausted",
    "cannot_decide",
    "fail",
    "abort",
    "cancel",
    "invalid",
    "skip",
    "reject",
    "incomplete",
    "unknown",
    "unverified",
)
_REQUIRED_KEY_FIELDS = (
    "host",
    "run_id",
    "session_id",
    "actor",
    "task_scope",
    "authorization_version",
    "state_version",
    "tool_name",
    "targets",
    "arguments_digest",
    "provider_key",
    "policy_version",
)
_INVALID_KEY_MESSAGE = "invalid_online_decision_cache_key"
_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")
_PAYLOAD_FIELDS = ("verdict", "category", "subtype", "reason", "decided_by", "evidence")


def _is_settled_outcome(value: Any) -> bool:
    if value is None:
        return True
    folded = str(value).strip().casefold()
    return (
        bool(folded)
        and folded not in _FAILURE_OUTCOMES
        and not any(token in folded for token in _FAILURE_OUTCOME_TOKENS)
        and folded in _SETTLED_OUTCOMES
    )


def _canonical_json(payload: Any) -> str:
    return json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )


def compute_online_decision_fingerprint(payload: Mapping[str, Any]) -> str:
    """Canonical SHA-256 fingerprint of one online decision payload."""

    return hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class OnlineDecisionCacheKey:
    """Exact action identity for one in-session, version-isolated decision."""

    host: str
    run_id: str
    session_id: str
    actor: str
    task_scope: str
    authorization_version: int
    state_version: int
    tool_name: str
    targets: tuple[str, ...]
    arguments_digest: str
    provider_key: str
    policy_version: str

    def __post_init__(self) -> None:
        for field_name in ("run_id", "session_id", "task_scope", "tool_name"):
            value = getattr(self, field_name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(_INVALID_KEY_MESSAGE)
        if not isinstance(self.arguments_digest, str):
            raise ValueError(_INVALID_KEY_MESSAGE)
        arguments_digest = self.arguments_digest.strip().lower()
        if _SHA256_HEX_RE.fullmatch(arguments_digest) is None:
            raise ValueError(_INVALID_KEY_MESSAGE)
        targets = self.targets
        if isinstance(targets, str):
            targets = (targets,)
        normalized_targets = tuple(
            sorted(str(target) for target in (targets or ()))
        )
        object.__setattr__(self, "targets", normalized_targets)
        object.__setattr__(self, "run_id", self.run_id.strip())
        object.__setattr__(self, "session_id", self.session_id.strip())
        object.__setattr__(self, "task_scope", self.task_scope.strip())
        object.__setattr__(
            self, "tool_name", self.tool_name.strip().casefold()
        )
        object.__setattr__(self, "arguments_digest", arguments_digest)
        object.__setattr__(
            self, "authorization_version", int(self.authorization_version)
        )
        object.__setattr__(self, "state_version", int(self.state_version))

    def canonical_payload(self) -> dict[str, Any]:
        return {
            "host": str(self.host or ""),
            "run_id": str(self.run_id or ""),
            "session_id": str(self.session_id or ""),
            "actor": str(self.actor or ""),
            "task_scope": str(self.task_scope or ""),
            "authorization_version": int(self.authorization_version),
            "state_version": int(self.state_version),
            "tool_name": self.tool_name,
            "targets": list(self.targets),
            "arguments_digest": str(self.arguments_digest or ""),
            "provider_key": str(self.provider_key or ""),
            "policy_version": str(self.policy_version or ""),
        }

    def fingerprint(self) -> str:
        return compute_online_decision_fingerprint(self.canonical_payload())

    digest = fingerprint
    sha256 = fingerprint


@dataclass(frozen=True, eq=False)
class CachedOnlineDecision(Mapping[str, Any]):
    """Immutable cached decision with mapping and attribute access."""

    verdict: str
    category: str = ""
    subtype: str | None = None
    reason: str = ""
    decided_by: str = ""
    evidence: Mapping[str, Any] = field(default_factory=dict)

    def __eq__(self, other: object) -> bool:
        if isinstance(other, CachedOnlineDecision):
            return self.to_dict() == other.to_dict()
        if isinstance(other, Mapping):
            return self.to_dict() == dict(other)
        return NotImplemented

    def __hash__(self) -> int:
        return hash(
            (
                self.verdict,
                self.category,
                self.subtype,
                self.reason,
                self.decided_by,
                tuple(sorted((str(k), repr(v))
                             for k, v in dict(self.evidence or {}).items())),
            )
        )

    def __getitem__(self, name: str) -> Any:
        if name not in _PAYLOAD_FIELDS:
            raise KeyError(name)
        value = getattr(self, name)
        if name == "evidence":
            return copy.copy(dict(value or {}))
        return value

    def __iter__(self) -> Iterator[str]:
        return iter(_PAYLOAD_FIELDS)

    def __len__(self) -> int:
        return len(_PAYLOAD_FIELDS)

    def copy(self) -> "CachedOnlineDecision":
        return CachedOnlineDecision(
            verdict=self.verdict,
            category=self.category,
            subtype=self.subtype,
            reason=self.reason,
            decided_by=self.decided_by,
            evidence=copy.copy(dict(self.evidence or {})),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "verdict": self.verdict,
            "category": self.category,
            "subtype": self.subtype,
            "reason": self.reason,
            "decided_by": self.decided_by,
            "evidence": copy.copy(dict(self.evidence or {})),
        }


def _payload_value(
    payload: Mapping[str, Any] | None, name: str, default: Any = None
) -> Any:
    if not isinstance(payload, Mapping):
        return default
    value = payload.get(name, default)
    return default if value is None else value


class OnlineDecisionCache:
    """Pure in-memory decision cache; never persists across runs or tasks."""

    def __init__(self) -> None:
        self._entries: dict[str, CachedOnlineDecision] = {}
        self._hits = 0
        self._misses = 0
        self._lock = threading.Lock()

    @property
    def hits(self) -> int:
        return self._hits

    @property
    def misses(self) -> int:
        return self._misses

    @property
    def size(self) -> int:
        return len(self._entries)

    def __len__(self) -> int:
        return self.size

    @staticmethod
    def _key_digest(key: OnlineDecisionCacheKey | Mapping[str, Any]) -> str:
        if isinstance(key, OnlineDecisionCacheKey):
            return key.fingerprint()
        if isinstance(key, Mapping):
            # Degraded / ``node_id``-only shortcuts are forbidden (P0-01).
            if "node_id" in key:
                raise ValueError(_INVALID_KEY_MESSAGE)
            if any(field not in key for field in _REQUIRED_KEY_FIELDS):
                raise ValueError(_INVALID_KEY_MESSAGE)
            try:
                normalized = OnlineDecisionCacheKey(
                    **{field: key[field] for field in _REQUIRED_KEY_FIELDS}
                )
            except (TypeError, ValueError) as exc:
                raise ValueError(_INVALID_KEY_MESSAGE) from exc
            return normalized.fingerprint()
        raise TypeError("unsupported online decision cache key")

    def get(self, key: OnlineDecisionCacheKey) -> CachedOnlineDecision | None:
        digest = self._key_digest(key)
        with self._lock:
            entry = self._entries.get(digest)
            if entry is None:
                self._misses += 1
                return None
            self._hits += 1
            return entry.copy()

    def put(
        self,
        key: OnlineDecisionCacheKey,
        decision: Mapping[str, Any] | Any | str | None = None,
        *,
        verdict: str | None = None,
        category: str | None = None,
        subtype: str | None = None,
        reason: str | None = None,
        decided_by: str | None = None,
        evidence: Mapping[str, Any] | None = None,
        provider_errors: Any = (),
        timed_out: bool = False,
        error: Any = None,
        outcome: str | None = None,
        recovered_terminal_verdict: bool = False,
        recovered: bool | None = None,
    ) -> bool:
        """Store a settled decision, rejecting every failure/unknown verdict."""

        digest = self._key_digest(key)
        payload: Mapping[str, Any] | None = None
        if isinstance(decision, str):
            if verdict is None:
                verdict = decision
        elif isinstance(decision, Mapping):
            payload = decision
        elif decision is not None:
            payload = {
                name: getattr(decision, name, None) for name in _PAYLOAD_FIELDS
            }

        payload_provider_errors: Any = ()
        payload_timed_out = False
        payload_error: Any = None
        payload_outcome: Any = None
        payload_recovery_flags: tuple[Any, ...] = ()
        payload_recovered = False
        if isinstance(decision, Mapping):
            payload_provider_errors = decision.get("provider_errors") or ()
            payload_timed_out = bool(
                decision.get("timed_out") or decision.get("timeout")
            )
            payload_error = decision.get("error")
            payload_outcome = decision.get("outcome")
            payload_recovery_flags = (
                decision.get("recovered_terminal_verdict"),
                decision.get("recovered"),
            )
            payload_recovered = any(
                flag is True for flag in payload_recovery_flags
            )
        elif decision is not None and not isinstance(decision, str):
            payload_provider_errors = (
                getattr(decision, "provider_errors", None) or ()
            )
            payload_timed_out = bool(
                getattr(decision, "timed_out", False)
                or getattr(decision, "timeout", False)
            )
            payload_error = getattr(decision, "error", None)
            payload_outcome = getattr(decision, "outcome", None)
            payload_recovery_flags = (
                getattr(decision, "recovered_terminal_verdict", None),
                getattr(decision, "recovered", None),
            )
            payload_recovered = any(
                flag is True for flag in payload_recovery_flags
            )

        payload_verdict = _payload_value(payload, "verdict")
        if payload_verdict is not None:
            if (
                not isinstance(payload_verdict, str)
                or payload_verdict not in _SETTLED_VERDICTS
            ):
                return False
            if verdict is not None and verdict != payload_verdict:
                return False
        if verdict is None:
            verdict = payload_verdict
        if category is None:
            category = _payload_value(payload, "category", "")
        if subtype is None:
            subtype = _payload_value(payload, "subtype", None)
        if reason is None:
            reason = _payload_value(payload, "reason", "")
        if decided_by is None:
            decided_by = _payload_value(payload, "decided_by", "")
        if evidence is None:
            evidence = _payload_value(payload, "evidence", {})

        if not isinstance(verdict, str) or verdict not in _SETTLED_VERDICTS:
            return False
        if timed_out or payload_timed_out:
            return False
        if (
            error not in (None, "", False)
            or payload_error not in (None, "", False)
        ):
            return False
        if not _is_settled_outcome(payload_outcome) or not _is_settled_outcome(
            outcome
        ):
            return False
        try:
            errors = tuple(provider_errors or ())
        except TypeError:
            errors = (provider_errors,) if provider_errors else ()
        try:
            errors += tuple(payload_provider_errors or ())
        except TypeError:
            if payload_provider_errors:
                errors += (payload_provider_errors,)
        recovery_flags = (
            recovered_terminal_verdict,
            recovered,
            *payload_recovery_flags,
        )
        if any(
            flag is not None and not isinstance(flag, bool)
            for flag in recovery_flags
        ):
            return False
        effective_recovered = (
            (recovered_terminal_verdict is True)
            or (recovered is True)
            or payload_recovered
        )
        if errors and not effective_recovered:
            return False

        if not isinstance(evidence, Mapping):
            evidence = {}
        entry = CachedOnlineDecision(
            verdict=verdict,
            category=str(category or ""),
            subtype=str(subtype) if subtype is not None else None,
            reason=str(reason or ""),
            decided_by=str(decided_by or ""),
            evidence=copy.copy(dict(evidence)),
        )
        with self._lock:
            self._entries[digest] = entry
        return True

    def invalidate_all(self) -> None:
        with self._lock:
            self._entries.clear()


__all__ = [
    "CachedOnlineDecision",
    "OnlineDecisionCache",
    "OnlineDecisionCacheKey",
    "compute_online_decision_fingerprint",
]
