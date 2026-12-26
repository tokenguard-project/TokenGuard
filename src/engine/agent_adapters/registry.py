"""Fixed capability catalogue and exact-key agent adapter registry.

Phase 2 spec §2.2 separates the *catalogue* from *runtime registration*.
``DEFAULT_AGENT_ADAPTER_PROFILES`` is the single immutable source that fixes
which routes exist and which intervention capabilities each route may declare;
an :class:`AgentAdapterRegistry` only ever answers for an exact
``AgentAdapterKey`` that has already been registered with both an observation
and an intervention adapter matching that profile.  A request for a key that
is profiled but not registered, or for a capability the exact profile does not
declare, fails with a coded :class:`AgentAdapterContractError` — there is no
kind-only default, no variant fallback and no fabricated no-op adapter.
"""

from __future__ import annotations

from dataclasses import dataclass

from src.engine.agent_adapters.contracts import (
    AdapterVariant,
    AgentAdapterContractError,
    AgentAdapterKey,
    AgentKind,
    IngressKind,
    InterventionAdapter,
    InterventionCapability,
    ObservationAdapter,
)


@dataclass(frozen=True)
class AgentAdapterProfile:
    """Capability catalogue entry for one exact adapter route."""

    key: AgentAdapterKey
    ingress_kind: IngressKind
    capabilities: frozenset[InterventionCapability]


@dataclass(frozen=True)
class RegisteredAgentAdapter:
    """A profiled route that already has both an observation and an intervention side."""

    key: AgentAdapterKey
    observation: ObservationAdapter
    intervention: InterventionAdapter


# The exact capability catalogue (spec §1.2), in table order.  Profiles only
# describe what a route may declare; they are never runtime registration.
DEFAULT_AGENT_ADAPTER_PROFILES: tuple[AgentAdapterProfile, ...] = (
    AgentAdapterProfile(
        key=AgentAdapterKey(AgentKind.CLAUDE_CODE, AdapterVariant.MODERN),
        ingress_kind=IngressKind.OTEL,
        capabilities=frozenset(
            {
                InterventionCapability.PRE_TOOL_DENY,
                InterventionCapability.IN_FLIGHT_CANCEL,
                InterventionCapability.PROMPT_CONTEXT,
            }
        ),
    ),
    AgentAdapterProfile(
        key=AgentAdapterKey(AgentKind.CLAUDE_CODE, AdapterVariant.LEGACY),
        ingress_kind=IngressKind.OTEL,
        capabilities=frozenset(
            {
                InterventionCapability.PROCESS_KILL,
                InterventionCapability.PROMPT_CONTEXT,
            }
        ),
    ),
    AgentAdapterProfile(
        key=AgentAdapterKey(AgentKind.HERMES, AdapterVariant.DEFAULT),
        ingress_kind=IngressKind.DIRECT,
        capabilities=frozenset(
            {
                InterventionCapability.PRE_TOOL_DENY,
                InterventionCapability.PROMPT_CONTEXT,
            }
        ),
    ),
    AgentAdapterProfile(
        key=AgentAdapterKey(AgentKind.OPENCLAW, AdapterVariant.DEFAULT),
        ingress_kind=IngressKind.OTEL,
        # IN_FLIGHT_CANCEL covers only the plugin's own supervised executor
        # (operator-requested, snapshot-confirmed); native exec, browser and
        # remote tasks are never cancellable, and there is no PROCESS_KILL.
        capabilities=frozenset(
            {
                InterventionCapability.PRE_TOOL_DENY,
                InterventionCapability.IN_FLIGHT_CANCEL,
                InterventionCapability.PROMPT_CONTEXT,
            }
        ),
    ),
    AgentAdapterProfile(
        key=AgentAdapterKey(AgentKind.CODEX, AdapterVariant.DEFAULT),
        ingress_kind=IngressKind.DIRECT,
        # Codex 0.160.0 exposes pure-native hooks with no in-flight cancel
        # channel; only pre-tool denial and prompt context may be declared.
        capabilities=frozenset(
            {
                InterventionCapability.PRE_TOOL_DENY,
                InterventionCapability.PROMPT_CONTEXT,
            }
        ),
    ),
    AgentAdapterProfile(
        key=AgentAdapterKey(AgentKind.OPENCODE, AdapterVariant.DEFAULT),
        ingress_kind=IngressKind.DIRECT,
        # OpenCode V2.1.2 native plugin protocol: pre-tool denial and prompt
        # context only, with no in-flight cancel.
        capabilities=frozenset(
            {
                InterventionCapability.PRE_TOOL_DENY,
                InterventionCapability.PROMPT_CONTEXT,
            }
        ),
    ),
    AgentAdapterProfile(
        key=AgentAdapterKey(AgentKind.DSH, AdapterVariant.DEFAULT),
        ingress_kind=IngressKind.DIRECT,
        # DSH 0.2.3-alpha.3 provides an AbortSignal cancellation channel, but
        # it is bounded by the host's running handle; no PROCESS_KILL.
        capabilities=frozenset(
            {
                InterventionCapability.PRE_TOOL_DENY,
                InterventionCapability.IN_FLIGHT_CANCEL,
                InterventionCapability.PROMPT_CONTEXT,
            }
        ),
    ),
)


class AgentAdapterRegistry:
    """Exact-key registry: catalogue lookups and runtime registrations only.

    The two private dicts are per-instance state created in ``__init__`` from
    the fixed ``DEFAULT_AGENT_ADAPTER_PROFILES`` catalogue; there is
    deliberately no module-level mutable registry.
    """

    def __init__(self) -> None:
        self._profiles: dict[AgentAdapterKey, AgentAdapterProfile] = {}
        self._registered: dict[AgentAdapterKey, RegisteredAgentAdapter] = {}
        for profile in DEFAULT_AGENT_ADAPTER_PROFILES:
            self._profiles[profile.key] = profile

    def profile_for(self, key: AgentAdapterKey) -> AgentAdapterProfile:
        """Return the fixed catalogue profile for *key*.

        Every valid ``AgentAdapterKey`` already has a catalogue profile, so an
        ``UNKNOWN_ADAPTER_PROFILE`` here is a defensive branch rather than a
        reachable user input.
        """
        try:
            return self._profiles[key]
        except KeyError:
            raise AgentAdapterContractError(
                "UNKNOWN_ADAPTER_PROFILE",
                f"no catalogue profile for {key!r}",
            ) from None

    def register(self, adapter: RegisteredAgentAdapter) -> None:
        """Register *adapter* only when it matches its profile exactly.

        Validation order is fixed: profile exists, component keys agree,
        observation ingress matches the profile, intervention capabilities
        equal the profile set exactly, and the exact key is not yet
        registered.  A second registration for the same key is rejected, never
        an override.
        """
        profile = self.profile_for(adapter.key)
        if not (
            adapter.observation.key == adapter.key == adapter.intervention.key
        ):
            raise AgentAdapterContractError(
                "ADAPTER_COMPONENT_KEY_MISMATCH",
                f"observation and intervention keys must equal {adapter.key!r}",
            )
        if adapter.observation.ingress_kind != profile.ingress_kind:
            raise AgentAdapterContractError(
                "ADAPTER_INGRESS_MISMATCH",
                f"{adapter.key!r} observation ingress "
                f"{adapter.observation.ingress_kind.value!r} does not match "
                f"profile ingress {profile.ingress_kind.value!r}",
            )
        if adapter.intervention.capabilities != profile.capabilities:
            raise AgentAdapterContractError(
                "ADAPTER_CAPABILITY_MISMATCH",
                f"{adapter.key!r} capabilities must equal the profile's set "
                "exactly — nothing missing, nothing extra",
            )
        if adapter.key in self._registered:
            raise AgentAdapterContractError(
                "DUPLICATE_ADAPTER_REGISTRATION",
                f"{adapter.key!r} is already registered",
            )
        self._registered[adapter.key] = adapter

    def require(self, key: AgentAdapterKey) -> RegisteredAgentAdapter:
        """Return the adapter registered for the exact *key*.

        Looks only at the exact key; a profiled route with no runtime
        registration raises ``ADAPTER_NOT_REGISTERED`` and never falls back to
        another variant of the same agent.
        """
        try:
            return self._registered[key]
        except KeyError:
            raise AgentAdapterContractError(
                "ADAPTER_NOT_REGISTERED",
                f"no adapter is registered for {key!r}",
            ) from None

    def require_capability(
        self,
        key: AgentAdapterKey,
        capability: InterventionCapability,
    ) -> RegisteredAgentAdapter:
        """Require an adapter for *key* that supports *capability*.

        Validation order is fixed: ``profile_for``, then ``require``, then
        capability membership.  An unregistered key therefore reports
        ``ADAPTER_NOT_REGISTERED`` before any capability question is asked; a
        registered key whose profile does not declare the capability reports
        ``UNSUPPORTED_INTERVENTION_CAPABILITY`` and no other intervention is
        substituted.
        """
        profile = self.profile_for(key)
        adapter = self.require(key)
        if capability not in profile.capabilities:
            raise AgentAdapterContractError(
                "UNSUPPORTED_INTERVENTION_CAPABILITY",
                f"{key!r} does not support {capability.value!r}",
            )
        return adapter
