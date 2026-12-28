"""In-memory intervention history shared by online governance and replay."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any

from src.engine.balance.followup import (
    NEXT_TOOL_ERROR,
    NO_SIGNAL,
    RETRY_AFTER_INTERVENTION,
    SHELL_TOOL_ALIASES,
    command_identity,
)
from src.engine.modeling.tool_action_identity import canonical_command_text

_SHELL_TOOLS = frozenset(tool.casefold() for tool in SHELL_TOOL_ALIASES) | {
    "pwsh", "powershell", "shell_command",
}
_GUIDANCE_ACTIONS = frozenset({"remind_post", "guide_post"})
_HIGH_COST_SUBTYPES = frozenset({"A.1", "C.1", "C.2"})


@dataclass
class _BehaviorStats:
    opportunities: int = 0
    delivered: int = 0
    model_visible: int = 0
    adoptions: int = 0
    ignored_recurrences: int = 0
    persistence_recoveries: int = 0
    suspected_harm_events: int = 0
    backoff_until_epoch: int = 0


@dataclass(frozen=True)
class _Intervention:
    delivery_id: str
    subtype: str
    target_key: str | None
    action: str
    command_strict: str | None
    command_effective: str | None
    decision_epoch: int
    actor: str
    command_scope: str | None


def _command_keys(command: str | None) -> tuple[str | None, str | None]:
    if not isinstance(command, str) or not command.strip():
        return None, None
    try:
        identity = command_identity("Bash", command)
    except UnicodeError:
        return None, None
    if identity is None:
        return canonical_command_text(command) or None, None
    effective = identity.effective if identity.directory_stable else None
    return identity.strict, effective


def _classify_followup(
    intervention: _Intervention,
    *,
    is_error: bool | None,
    tool_name: str | None,
    target_key: str | None,
    command_text: str | None,
    command_scope: str | None,
) -> str:
    if is_error is True:
        return NEXT_TOOL_ERROR
    if is_error is None:
        return NO_SIGNAL

    both_targets_known = bool(intervention.target_key and target_key)
    same_target = both_targets_known and intervention.target_key == target_key
    next_is_shell = is_shell_tool(tool_name)
    if intervention.command_strict or intervention.command_effective:
        if not next_is_shell:
            return "adopted_switch" if tool_name else NO_SIGNAL
        strict, effective = _command_keys(command_text)
        if intervention.command_scope and command_scope:
            if intervention.command_scope != command_scope:
                return "adopted_switch"
        elif both_targets_known and not same_target:
            return "adopted_switch"
        if (
            same_target
            or (strict and strict == intervention.command_strict)
            or (effective and effective == intervention.command_effective)
        ):
            return RETRY_AFTER_INTERVENTION
        if strict or both_targets_known:
            return "adopted_switch"
    elif both_targets_known:
        return RETRY_AFTER_INTERVENTION if same_target else "adopted_switch"
    return NO_SIGNAL


def is_shell_tool(tool_name: str | None) -> bool:
    return isinstance(tool_name, str) and tool_name.strip().casefold() in _SHELL_TOOLS


class SessionBehaviorLedger:
    """Collect evidence and expose opt-in policy queries for callers."""

    def __init__(self, *, backoff_window_epochs: int = 4) -> None:
        self._backoff_window_epochs = backoff_window_epochs
        self._by_subtype: dict[str, _BehaviorStats] = {}
        self._by_target: dict[tuple[str, str], _BehaviorStats] = {}
        self._deliveries: dict[str, _Intervention] = {}
        self._visible: set[str] = set()
        self._last_visible: dict[str, _Intervention] = {}
        self._consumed: set[str] = set()
        self._recovery_keys: set[str | tuple[str, str | None, int]] = set()
        self._backoff_watermarks: dict[str, tuple[int, int]] = {}

    def _stats(
        self, subtype: str, target_key: str | None
    ) -> tuple[_BehaviorStats, ...]:
        stats = self._by_subtype.setdefault(subtype, _BehaviorStats())
        if target_key is None:
            return (stats,)
        target_stats = self._by_target.setdefault(
            (subtype, target_key), _BehaviorStats()
        )
        return stats, target_stats

    def record_opportunity(self, *, subtype: str, target_key: str | None = None) -> None:
        for stats in self._stats(subtype, target_key):
            stats.opportunities += 1

    def record_delivery(
        self,
        *,
        delivery_id: str,
        subtype: str,
        target_key: str | None = None,
        action: str,
        decision_epoch: int,
        actor: str = "",
        tool_name: str | None = None,
        command_text: str | None = None,
        command_strict: str | None = None,
        command_effective: str | None = None,
        command_scope: str | None = None,
        model_visible: bool = True,
    ) -> None:
        """Record an emitted payload and optionally its confirmed visibility."""

        if delivery_id not in self._deliveries:
            if (
                (tool_name is None or is_shell_tool(tool_name))
                and command_strict is None
                and command_effective is None
            ):
                command_strict, command_effective = _command_keys(command_text)
            self._deliveries[delivery_id] = _Intervention(
                delivery_id, subtype, target_key, action, command_strict,
                command_effective, decision_epoch, actor, command_scope,
            )
            for stats in self._stats(subtype, target_key):
                stats.delivered += 1
        if model_visible:
            self.mark_model_visible(delivery_id)

    def mark_model_visible(self, delivery_id: str) -> None:
        intervention = self._deliveries.get(delivery_id)
        if (
            intervention is None
            or delivery_id in self._visible
            or delivery_id in self._consumed
        ):
            return
        self._visible.add(delivery_id)
        for stats in self._stats(intervention.subtype, intervention.target_key):
            stats.model_visible += 1
        previous = self._last_visible.get(intervention.actor)
        if previous is None or intervention.decision_epoch >= previous.decision_epoch:
            self._last_visible[intervention.actor] = intervention

    def withdraw_delivery(self, delivery_id: str) -> None:
        """Exclude a contradicted delivery from any later attribution."""

        self._consumed.add(delivery_id)

    def observe_post_intervention_call(
        self,
        *,
        is_error: bool | None,
        tool_name: str | None,
        target_key: str | None = None,
        command_text: str | None = None,
        decision_epoch: int,
        actor: str = "",
        command_scope: str | None = None,
    ) -> dict[str, str | None]:
        """Consume at most one distinct-decision result per visible delivery."""

        intervention = self._last_visible.get(actor)
        if (
            intervention is None
            or intervention.delivery_id in self._consumed
            or decision_epoch <= intervention.decision_epoch
        ):
            return {"signal": NO_SIGNAL, "linked_delivery_id": None, "subtype": None}

        self._consumed.add(intervention.delivery_id)
        signal = _classify_followup(
            intervention,
            is_error=is_error,
            tool_name=tool_name,
            target_key=target_key,
            command_text=command_text,
            command_scope=command_scope,
        )
        for stats in self._stats(intervention.subtype, intervention.target_key):
            if signal == NEXT_TOOL_ERROR:
                stats.suspected_harm_events += 1
            elif (
                signal == RETRY_AFTER_INTERVENTION
                and intervention.action in _GUIDANCE_ACTIONS
            ):
                stats.ignored_recurrences += 1
            elif signal == "adopted_switch":
                stats.adoptions += 1
        return {
            "signal": signal,
            "linked_delivery_id": intervention.delivery_id,
            "subtype": intervention.subtype,
        }

    def record_persistence_recovery(
        self,
        *,
        subtype: str,
        current_epoch: int,
        target_key: str | None = None,
        recovery_id: str | None = None,
    ) -> None:
        """Record a successful Balance release once per originating denial."""

        key = (
            recovery_id
            if recovery_id is not None
            else (subtype, target_key, current_epoch)
        )
        if key in self._recovery_keys:
            return
        self._recovery_keys.add(key)
        for stats in self._stats(subtype, target_key):
            stats.persistence_recoveries += 1
            stats.suspected_harm_events += 1

    def should_escalate_repeat_guidance(
        self, subtype: str, target_key: str | None
    ) -> tuple[bool, int]:
        stats = (
            self._by_subtype.get(subtype)
            if target_key is None
            else self._by_target.get((subtype, target_key))
        )
        count = stats.ignored_recurrences if stats is not None else 0
        return count >= 2, count

    def should_backoff_rule(
        self, subtype: str, current_epoch: int
    ) -> tuple[bool, str | None]:
        if subtype == "E.2":
            return False, None
        stats = self._by_subtype.get(subtype)
        if stats is None:
            return False, None
        reason = f"session_ledger_backoff:{subtype}"
        if current_epoch < stats.backoff_until_epoch:
            return True, reason
        prior_recoveries, prior_harm = self._backoff_watermarks.get(subtype, (0, 0))
        if (
            stats.persistence_recoveries - prior_recoveries >= 2
            or stats.suspected_harm_events - prior_harm >= 2
        ):
            stats.backoff_until_epoch = current_epoch + self._backoff_window_epochs
            self._backoff_watermarks[subtype] = (
                stats.persistence_recoveries, stats.suspected_harm_events,
            )
            return True, reason
        return False, None

    def rank_competing_hits(self, hits: Sequence[Any]) -> list[Any]:
        def priority(hit: Any) -> tuple[bool, bool, int]:
            subtype = hit.subtype.policy_subtype
            stats = self._by_subtype.get(subtype)
            recurrence = stats.ignored_recurrences if stats is not None else 0
            return subtype != "E.2", subtype not in _HIGH_COST_SUBTYPES, -recurrence

        return sorted(hits, key=priority)

    def snapshot(self) -> dict[str, Any]:
        by_target: dict[str, dict[str, Any]] = {}
        for (subtype, target_key), stats in self._by_target.items():
            by_target.setdefault(subtype, {})[target_key] = asdict(stats)
        return {
            "by_subtype": {key: asdict(stats) for key, stats in self._by_subtype.items()},
            "by_target": by_target,
        }
