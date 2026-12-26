"""The one production entry that serves a C32 run through real adapters.

T2-07 closes the last gap between the four native adapters and the single
approved runner: callers still had to select an adapter per host, prove the
launcher-observed build, and wire ``session_dispatch`` themselves.  This module
does exactly that and nothing more.

* It selects **one** adapter instance for each canonical host that appears in
  the bindings and routes every runner-owned session to that host's existing
  ``handle_bound`` entry.  It never opens a second ``NativeSession``.
* It requires the launcher's ``observed_versions`` evidence, accepts only the
  known canonical names (and the one confirmed ``claude_code`` alias), and
  rejects a missing, unsupported or conflicting build **before** the run opens
  its listener.
* It verifies that each :class:`SessionKey` states the same host, run, session,
  actor, generation, arm, revision and version as its :class:`Binding`.  A
  drift is refused, never repaired behind the caller's back.
* It reuses :func:`src.harness.native_session.serve_run` for transport,
  accounting and finalisation; it copies no transport, transaction or
  detection logic and starts no separate server.

The observed versions are evidence read by a launcher, not a live probe.
This module makes no claim that any release was executed on this machine.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from pathlib import Path
from types import MappingProxyType

from src.engine.agent_adapters.claude_online import ClaudeOnlineHookBridge
from src.engine.agent_adapters.codex import CodexOnlineHookBridge
from src.engine.agent_adapters.dsh import DshOnlineBridge
from src.engine.agent_adapters.harness_identity import (
    EXPERIMENT_LOCKED_BINARY_SHA256,
    canonical_harness_name,
    supports_experiment_harness_version,
    supports_harness_version,
)
from src.engine.agent_adapters.native_session import Binding, NativeSession
from src.engine.agent_adapters.opencode import OpenCodeOnlineBridge
from src.harness.native_session import (
    NativeRun,
    run_for,
    serve_run,
)
from src.harness.receipt_store import Receipt, SessionKey

__all__ = ["serve_rq4_run"]


def _canonical_host(host: object) -> str:
    canonical = canonical_harness_name(host)
    if canonical is None:
        raise ValueError(f"unknown_host: {host!r}")
    return canonical


_IDENTITY_FIELDS = (
    "host",
    "run_id",
    "session_id",
    "actor",
    "generation",
    "arm",
    "revision",
    "version",
)


def _binding_identity(binding: Binding) -> tuple[object, ...]:
    host, run, session, actor, generation = binding.scope
    return (
        host,
        run,
        session,
        actor,
        generation,
        binding.arm.value,
        binding.revision,
        binding.version,
    )


_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")
_ZERO_SHA256 = "0" * 64


def _check_key_binding(
    key: object,
    binding: object,
    *,
    allow_compat_versions: bool = False,
) -> tuple[str, tuple[object, ...]]:
    """Validate one key/binding pair once and return its canonical identity.

    The key is never rewritten and the binding keeps its own host spelling.
    The returned canonical host is what the route and duplicate-scope check
    use, so the same full scope cannot enter twice under two alias spellings.
    """

    if not isinstance(key, SessionKey):
        raise TypeError("bindings must be keyed by SessionKey")
    if not isinstance(binding, Binding):
        raise TypeError("bindings must map SessionKey to Binding")
    identity = _binding_identity(binding)
    for name, expected in zip(_IDENTITY_FIELDS, identity):
        declared = getattr(key, name)
        if declared != expected:
            raise ValueError(
                "session_key_mismatch: "
                f"field={name!r} key={declared!r} "
                f"binding={expected!r}"
            )
    host, run, session, actor, generation = binding.scope
    for value in (host, run, session, actor):
        if not isinstance(value, str) or not value:
            raise ValueError("invalid_scope")
    if (
        isinstance(generation, bool)
        or not isinstance(generation, int)
        or generation < 0
    ):
        raise ValueError("invalid_scope")
    canonical = _canonical_host(host)
    version_ok = (
        supports_harness_version
        if allow_compat_versions
        else supports_experiment_harness_version
    )
    if not version_ok(host, binding.version):
        raise ValueError(
            "unknown_host_version: "
            f"host={host!r} version={binding.version!r}"
        )
    return canonical, identity


def _resolve_observed_versions(
    bindings: Mapping[SessionKey, Binding],
    observed_versions: object,
    *,
    allow_compat_versions: bool = False,
) -> dict[str, str]:
    """Validate the launcher's build evidence against every binding.

    Only known canonical host names (plus the confirmed ``claude_code`` alias)
    are accepted.  The evidence must exist, must be a locked build for the
    host, and must be exactly the binding's declared version.  All of this is
    checked here, before :func:`serve_run` opens its listener.
    """

    if not isinstance(observed_versions, Mapping):
        raise ValueError("observed_versions_required")

    version_ok = (
        supports_harness_version
        if allow_compat_versions
        else supports_experiment_harness_version
    )
    resolved: dict[str, str] = {}
    for raw_host, raw_version in observed_versions.items():
        canonical = canonical_harness_name(raw_host)
        if canonical is None:
            raise ValueError(
                f"observed_version_unsupported: host={raw_host!r}"
            )
        if not isinstance(raw_version, str) or not raw_version.strip():
            raise ValueError(
                f"observed_version_unsupported: host={raw_host!r}"
            )
        if not version_ok(canonical, raw_version):
            raise ValueError(
                "observed_version_unsupported: "
                f"host={raw_host!r} version={raw_version!r}"
            )
        previous = resolved.get(canonical)
        if previous is not None and previous != raw_version:
            raise ValueError(
                "observed_version_conflict: "
                f"host={canonical!r} {previous!r} != {raw_version!r}"
            )
        resolved[canonical] = raw_version

    seen: dict[tuple[object, ...], SessionKey] = {}
    for key, binding in bindings.items():
        canonical, identity = _check_key_binding(
            key,
            binding,
            allow_compat_versions=allow_compat_versions,
        )
        # One canonical full scope may be registered only once; the alias
        # spelling is not a second session.  Different actors keep different
        # scopes because the actor stays part of the identity.
        scope = (canonical, *identity[1:])
        previous = seen.get(scope)
        if previous is not None:
            raise ValueError(
                "duplicate_session_scope: "
                f"host={canonical!r} scope={scope!r} "
                f"keys={previous!r} and {key!r}"
            )
        seen[scope] = key
        observed = resolved.get(canonical)
        if observed is None:
            raise ValueError(
                f"observed_version_missing: host={canonical!r}"
            )
        if observed != binding.version:
            raise ValueError(
                "observed_version_conflict: "
                f"host={canonical!r} observed={observed!r} "
                f"binding={binding.version!r}"
            )
    return resolved


def _binding_platform(
    bindings: Mapping[SessionKey, Binding], canonical: str
) -> str | None:
    """The one proven platform for a host, or ``None`` when not proven."""

    platforms = {
        binding.path_platform
        for binding in bindings.values()
        if _canonical_host(binding.scope[0]) == canonical
        and binding.path_platform is not None
    }
    if len(platforms) > 1:
        raise ValueError(
            f"conflicting_path_platform: host={canonical!r} {sorted(platforms)!r}"
        )
    if len(platforms) == 1:
        return next(iter(platforms))
    return None


def _validate_contexts(
    bindings: Mapping[SessionKey, Binding],
    contexts: Mapping[SessionKey, object],
) -> None:
    """Ensure every supplied context belongs to a registered host dialect."""

    from src.harness.native_session import _HOST_DIALECT_SPECS  # noqa: PLC0415

    for key, context in contexts.items():
        binding = bindings.get(key)
        if binding is None:
            raise ValueError(
                f"context_dialect_mismatch: unknown_key={key!r}"
            )
        canonical = _canonical_host(binding.scope[0])
        spec = _HOST_DIALECT_SPECS.get(canonical)
        dialect = getattr(context, "dialect", None)
        actual = (
            getattr(dialect, "source_ref_type", None),
            getattr(dialect, "tool_call_ref_type", None),
        )
        if spec is None or actual != (spec[2], spec[3]):
            raise ValueError(
                f"context_dialect_mismatch: host={canonical!r} actual={actual!r}"
            )


def _adapter_for(
    canonical: str, bindings: Mapping[SessionKey, Binding]
) -> object:
    """Build the one adapter instance for a canonical host."""

    if canonical == "claude":
        return ClaudeOnlineHookBridge()
    if canonical == "codex":
        return CodexOnlineHookBridge()
    if canonical == "opencode":
        return OpenCodeOnlineBridge(
            path_platform=_binding_platform(bindings, canonical)
        )
    if canonical == "dsh":
        return DshOnlineBridge()
    raise ValueError(f"unknown_host: {canonical!r}")


def _session_dispatch(
    adapters: Mapping[str, object],
    *,
    event_enricher: Callable[
        [NativeSession, Mapping[str, object]], Mapping[str, object]
    ]
    | None = None,
    dispatch_observer: Callable[
        [NativeSession, Mapping[str, object], Receipt], None
    ]
    | None = None,
) -> Callable[[NativeSession, Mapping[str, object]], Receipt]:
    """Route each runner-owned session to its host's ``handle_bound``."""

    def dispatch(
        session: NativeSession, event: Mapping[str, object]
    ) -> Receipt:
        if not isinstance(session, NativeSession):
            raise TypeError("session must be a NativeSession")
        canonical = _canonical_host(session.binding.scope[0])
        adapter = adapters.get(canonical)
        if adapter is None:
            raise ValueError(f"unregistered_host: {canonical!r}")
        dispatched = event
        if event_enricher is not None and event.get("kind") != "ack":
            dispatched = event_enricher(session, event)
        # The existing bound entry is the only dispatch: no transport,
        # detection or acknowledgement is re-implemented here, and the
        # session handed in is never reopened.
        receipt = adapter.handle_bound(session, dispatched)
        if dispatch_observer is not None:
            dispatch_observer(session, dispatched, receipt)
        return receipt

    return dispatch


def _resolve_observed_binary_digests(
    bindings: Mapping[SessionKey, Binding],
    observed_binary_digests: object,
    *,
    allow_compat_versions: bool = False,
) -> dict[str, str]:
    """Validate SHA-256 binary build fingerprints for all hosts."""

    if not isinstance(observed_binary_digests, Mapping):
        raise ValueError("observed_binary_digest_invalid: mapping required")
    resolved: dict[str, str] = {}
    for raw_host, raw_digest in observed_binary_digests.items():
        canonical = canonical_harness_name(raw_host)
        if canonical is None:
            raise ValueError(
                f"observed_binary_digest_unsupported_host: host={raw_host!r}"
            )
        if (
            not isinstance(raw_digest, str)
            or not _SHA256_HEX_RE.fullmatch(raw_digest)
            or raw_digest == _ZERO_SHA256
        ):
            raise ValueError(
                f"observed_binary_digest_invalid: host={raw_host!r}"
            )
        if not allow_compat_versions:
            expected = EXPERIMENT_LOCKED_BINARY_SHA256.get(canonical)
            if expected is None or raw_digest != expected:
                raise ValueError(
                    "observed_binary_digest_mismatch: "
                    f"host={canonical!r} expected={expected!r} "
                    f"observed={raw_digest!r}"
                )
        previous = resolved.get(canonical)
        if previous is not None and previous != raw_digest:
            raise ValueError(
                "observed_binary_digest_conflict: "
                f"host={canonical!r} {previous!r} != {raw_digest!r}"
            )
        resolved[canonical] = raw_digest

    for binding in bindings.values():
        canonical = _canonical_host(binding.scope[0])
        if canonical not in resolved:
            raise ValueError(
                f"observed_binary_digest_missing: host={canonical!r}"
            )
    return resolved


def serve_rq4_run(
    root: Path,
    bindings: Mapping[SessionKey, Binding],
    *,
    observed_versions: Mapping[str, str],
    observed_binary_digests: Mapping[str, str] | None = None,
    allow_compat_versions: bool = False,
    contexts: Mapping[SessionKey, object] | None = None,
    owner: str | None = None,
    pricing: object | None = None,
    adopt_host_session_id: bool = False,
    event_enricher: Callable[
        [NativeSession, Mapping[str, object]], Mapping[str, object]
    ]
    | None = None,
    dispatch_observer: Callable[
        [NativeSession, Mapping[str, object], Receipt], None
    ]
    | None = None,
) -> NativeRun:
    """Run the approved native runner through the real per-host adapters.

    ``observed_versions`` is the launcher's ``{host: version}`` evidence.  It
    is required and validated before the listener starts.  ``contexts`` is
    optional; when omitted the runner uses the proven native default context.
    """

    if not isinstance(bindings, Mapping) or not bindings:
        raise ValueError("empty_bindings")
    if contexts is not None and not isinstance(contexts, Mapping):
        raise ValueError("invalid_contexts")

    _resolve_observed_versions(
        bindings,
        observed_versions,
        allow_compat_versions=allow_compat_versions,
    )
    resolved_digests: dict[str, str] | None = None
    if not allow_compat_versions and observed_binary_digests is None:
        raise ValueError("observed_binary_digest_missing")
    if observed_binary_digests is not None:
        resolved_digests = _resolve_observed_binary_digests(
            bindings,
            observed_binary_digests,
            allow_compat_versions=allow_compat_versions,
        )
    if contexts is not None:
        _validate_contexts(bindings, contexts)

    adapters: dict[str, object] = {}
    for binding in bindings.values():
        canonical = _canonical_host(binding.scope[0])
        _binding_platform(bindings, canonical)
        if canonical not in adapters:
            adapters[canonical] = _adapter_for(canonical, bindings)

    serve_run(
        root,
        bindings,
        contexts=contexts,
        owner=owner,
        pricing=pricing,
        session_dispatch=_session_dispatch(
            adapters,
            event_enricher=event_enricher,
            dispatch_observer=dispatch_observer,
        ),
        adopt_host_session_id=adopt_host_session_id,
    )
    run = run_for(root)
    if run is None:
        raise RuntimeError("runner_not_registered")
    if resolved_digests is not None:
        run.observed_binary_digests = MappingProxyType(resolved_digests)
    return run
