"""Zero-side-effect observe wrapper for TokenGuard user-plugin hosts.

Observation mode never lets a delivery, block, injection or ACK reach the
host; active mode keeps ordinary interventions but always strips the Stop
hook's blocking capability so a turn can never be forced to continue.
"""

from __future__ import annotations

import copy
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, Literal

from src.engine.agent_adapters.harness_identity import canonical_user_plugin_host

from .host_metadata import PRODUCT_HOSTS
from .receipts import sanitize_new_host_output

_EVENT_NAME_KEYS = ("hook_event_name", "event_name", "name", "event", "type")
_VALID_CONDITIONS = frozenset({"active", "observe", "off"})


def _extract_event_name(event: Mapping[str, Any] | None, host: str = "") -> str:
    if event is None or not isinstance(event, Mapping):
        return ""
    keys = _EVENT_NAME_KEYS
    if host == "antigravity":
        keys = ("hookEventName", *_EVENT_NAME_KEYS)
    for key in keys:
        value = event.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    payload = event.get("payload")
    if isinstance(payload, Mapping):
        for key in keys:
            value = payload.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
    return ""


def _is_dsh_pre_execute(event: Mapping[str, Any] | None) -> bool:
    if event is None or not isinstance(event, Mapping):
        return False
    if _extract_event_name(event) == "tools/pre-execute":
        return True
    if event.get("kind") == "pre_tool":
        return True
    payload = event.get("payload")
    if isinstance(payload, Mapping) and payload.get("kind") == "pre_tool":
        return True
    return False


def _require_host(host: str) -> str:
    canonical = canonical_user_plugin_host(host)
    if canonical is None or canonical not in PRODUCT_HOSTS:
        raise ValueError(f"unsupported_host: {host!r}")
    return canonical


@dataclass(frozen=True)
class ObservationRecord:
    """Redacted observation summary, never raw prompt or delivery text."""

    host: str
    event_name: str
    condition: Literal["active", "observe", "off"]
    proposed_delivery_ids: tuple[str, ...]
    proposed_count: int
    decision: str
    suppressed_stop_block: bool = False
    suppressed_intervention: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "host": self.host,
            "event_name": self.event_name,
            "condition": self.condition,
            "proposed_delivery_ids": list(self.proposed_delivery_ids),
            "proposed_count": self.proposed_count,
            "decision": self.decision,
            "suppressed_stop_block": self.suppressed_stop_block,
            "suppressed_intervention": self.suppressed_intervention,
        }


def neutral_wire_body(
    host: str, event: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    canonical = _require_host(host)
    if canonical == "claude":
        return {"output": {}}
    if canonical == "dsh" and _is_dsh_pre_execute(event):
        return {"decision": "allow"}
    return {}


def neutral_wire_envelope(
    host: str,
    event: Mapping[str, Any] | None = None,
    seq: int = 0,
) -> dict[str, Any]:
    return {
        "seq": int(seq),
        "body": neutral_wire_body(host, event),
        "delivery_ids": [],
    }


def _deep_copy_mapping(value: Mapping[str, Any]) -> dict[str, Any]:
    copied = dict(value)
    if isinstance(copied.get("body"), Mapping):
        copied["body"] = copy.deepcopy(dict(copied["body"]))
    return copy.deepcopy(copied)


def _normalize_response_to_dict(response: Any) -> dict[str, Any]:
    if isinstance(response, Mapping):
        return _deep_copy_mapping(response)
    if hasattr(response, "body"):
        body = getattr(response, "body", None)
        result: dict[str, Any] = {
            "seq": int(getattr(response, "seq", 0) or 0),
            "body": (
                copy.deepcopy(dict(body)) if isinstance(body, Mapping) else {}
            ),
            "delivery_ids": list(getattr(response, "delivery_ids", ()) or ()),
        }
        written = getattr(response, "written_delivery_ids", None)
        if written is not None:
            result["written_delivery_ids"] = list(written)
        texts = getattr(response, "delivery_texts", None)
        if texts is not None:
            if isinstance(texts, Mapping):
                result["delivery_texts"] = copy.deepcopy(dict(texts))
            elif isinstance(texts, (list, tuple)):
                result["delivery_texts"] = dict(texts)
            else:
                result["delivery_texts"] = copy.deepcopy(texts)
        return result
    return {}


def _clear_delivery_fields(target: dict[str, Any]) -> None:
    if "delivery_ids" in target:
        target["delivery_ids"] = []
    if "written_delivery_ids" in target:
        target["written_delivery_ids"] = []
    if "delivery_texts" in target:
        target["delivery_texts"] = {}


def sanitize_active_response(
    host: str,
    event: Mapping[str, Any] | None,
    response: Any,
) -> tuple[dict[str, Any], dict[str, Any]]:
    canonical = _require_host(host)
    event_name = _extract_event_name(event, canonical)
    meta: dict[str, Any] = {
        "suppressed_stop_block": False,
        "event_name": event_name,
        "host": canonical,
    }

    normalized = _normalize_response_to_dict(response)
    is_envelope = isinstance(normalized.get("body"), Mapping)
    if is_envelope:
        sanitized = normalized
        body = sanitized["body"]
    else:
        sanitized = normalized
        body = sanitized

    if canonical in ("antigravity", "cursor"):
        output = sanitize_new_host_output(canonical, event_name, body)
        if event_name in {"Stop", "stop", "subagentStop"}:
            meta["suppressed_stop_block"] = bool(body or normalized.get("delivery_ids"))
        if not is_envelope:
            return output, meta
        sanitized["body"] = output
        if _decision_for_body(canonical, output) not in {"deny", "remind"}:
            _clear_delivery_fields(sanitized)
        return sanitized, meta

    if canonical == "claude" and event_name in {"Stop", "SubagentStop"}:
        had_output = bool(body.get("output"))
        had_deliveries = bool(normalized.get("delivery_ids")) or bool(
            normalized.get("written_delivery_ids")
        ) or bool(normalized.get("delivery_texts"))
        body["output"] = {}
        if is_envelope:
            sanitized["delivery_ids"] = []
            _clear_delivery_fields(sanitized)
        else:
            _clear_delivery_fields(sanitized)
        meta["suppressed_stop_block"] = had_output or had_deliveries
        return sanitized, meta

    if canonical == "codex" and event_name in {"Stop", "SubagentStop"}:
        specific = body.get("hookSpecificOutput")
        blocked = body.get("decision") == "block" or (
            isinstance(specific, Mapping)
            and (
                specific.get("decision") == "block"
                or specific.get("permissionDecision") == "deny"
            )
        )
        if blocked:
            if is_envelope:
                sanitized["body"] = {}
                sanitized["delivery_ids"] = []
                _clear_delivery_fields(sanitized)
            else:
                sanitized = {}
            meta["suppressed_stop_block"] = True
        return sanitized, meta

    return sanitized, meta


def _decision_for_body(canonical: str, body: Mapping[str, Any]) -> str:
    if canonical == "claude":
        output = body.get("output")
        inner = output if isinstance(output, Mapping) else body
        specific = inner.get("hookSpecificOutput")
        specific_map = specific if isinstance(specific, Mapping) else {}
        if specific_map.get("permissionDecision") == "deny":
            return "deny"
        if inner.get("decision") == "block":
            return "block"
        if specific_map.get("additionalContext"):
            return "remind"
        return "neutral"
    if canonical == "codex":
        specific = body.get("hookSpecificOutput")
        specific_map = specific if isinstance(specific, Mapping) else {}
        if body.get("decision") == "block":
            return "block"
        if specific_map.get("permissionDecision") == "deny":
            return "deny"
        if specific_map.get("additionalContext"):
            return "remind"
        return "neutral"
    if canonical in ("antigravity", "cursor"):
        permission = body.get("decision" if canonical == "antigravity" else "permission")
        if permission in ("deny", "allow"):
            return permission
        context = body.get("additional_context")
        if body.get("injectSteps") or (isinstance(context, str) and context.strip()):
            return "remind"
        return "neutral"
    if body.get("decision") == "deny":
        return "deny"
    if body.get("decision") == "allow":
        return "allow"
    if body.get("replacement_content"):
        return "shape"
    return "neutral"


def _extract_observation(
    host: str,
    event: Mapping[str, Any] | None,
    condition: Literal["active", "observe", "off"],
    response: Mapping[str, Any],
    *,
    suppressed_stop_block: bool,
    suppressed_intervention: bool,
) -> ObservationRecord:
    canonical = _require_host(host)
    event_name = _extract_event_name(event, canonical)
    if condition == "off":
        proposed: tuple[str, ...] = ()
    else:
        collected: list[str] = []
        seen: set[str] = set()

        def _add(values: Any) -> None:
            if isinstance(values, (list, tuple)):
                for item in values:
                    if isinstance(item, str) and item and item not in seen:
                        seen.add(item)
                        collected.append(item)

        _add(response.get("delivery_ids"))
        _add(response.get("written_delivery_ids"))
        texts = response.get("delivery_texts")
        if isinstance(texts, Mapping):
            _add(list(texts.keys()))
        proposed = tuple(collected)

    body_raw = response.get("body")
    body = body_raw if isinstance(body_raw, Mapping) else response
    decision = (
        "off" if condition == "off" else _decision_for_body(canonical, body)
    )
    return ObservationRecord(
        host=canonical,
        event_name=event_name,
        condition=condition,
        proposed_delivery_ids=proposed,
        proposed_count=len(proposed),
        decision=decision,
        suppressed_stop_block=bool(suppressed_stop_block),
        suppressed_intervention=bool(suppressed_intervention),
    )


def _effective_seq(
    seq: int | None, raw_response: Any
) -> int:
    if seq is not None:
        try:
            return int(seq)
        except (TypeError, ValueError):
            return 0
    if isinstance(raw_response, Mapping):
        raw_seq = raw_response.get("seq", 0)
    else:
        raw_seq = getattr(raw_response, "seq", 0)
    if raw_seq is None or isinstance(raw_seq, bool):
        return 0
    try:
        return int(raw_seq)
    except (TypeError, ValueError):
        return 0


def enforce_condition_boundary(
    condition: Literal["active", "observe", "off"],
    host: str,
    event: Mapping[str, Any] | None,
    raw_response: Any = None,
    *,
    seq: int | None = None,
) -> tuple[dict[str, Any], ObservationRecord]:
    if not isinstance(condition, str) or condition not in _VALID_CONDITIONS:
        raise ValueError(f"invalid_condition: {condition!r}")
    canonical = _require_host(host)
    effective_seq = _effective_seq(seq, raw_response)

    if condition == "off":
        record = ObservationRecord(
            host=canonical,
            event_name=_extract_event_name(event, canonical),
            condition="off",
            proposed_delivery_ids=(),
            proposed_count=0,
            decision="off",
            suppressed_stop_block=False,
            suppressed_intervention=False,
        )
        return neutral_wire_envelope(canonical, event, seq=effective_seq), record

    if condition == "observe":
        normalized = (
            _normalize_response_to_dict(raw_response)
            if raw_response is not None
            else {}
        )
        record = _extract_observation(
            canonical,
            event,
            "observe",
            normalized,
            suppressed_stop_block=False,
            suppressed_intervention=True,
        )
        return neutral_wire_envelope(canonical, event, seq=effective_seq), record

    normalized = (
        _normalize_response_to_dict(raw_response)
        if raw_response is not None
        else neutral_wire_envelope(canonical, event, seq=effective_seq)
    )
    sanitized, meta = sanitize_active_response(canonical, event, normalized)
    if isinstance(sanitized.get("body"), Mapping):
        envelope = dict(sanitized)
        envelope.setdefault("seq", effective_seq)
        envelope.setdefault("delivery_ids", [])
    else:
        envelope = {
            "seq": effective_seq,
            "body": sanitized,
            "delivery_ids": [],
        }
    record = _extract_observation(
        canonical,
        event,
        "active",
        envelope,
        suppressed_stop_block=meta["suppressed_stop_block"],
        suppressed_intervention=meta["suppressed_stop_block"],
    )
    return envelope, record


class ObserveModeAdapter:
    """Apply the active/observe/off condition boundary around one host call."""

    def __init__(
        self, *, condition: Literal["active", "observe", "off"] = "observe"
    ) -> None:
        if not isinstance(condition, str) or condition not in _VALID_CONDITIONS:
            raise ValueError(f"invalid_condition: {condition!r}")
        self.condition = condition
        self.records: list[ObservationRecord] = []
        self.ack_attempts_suppressed: int = 0

    def process(
        self,
        host: str,
        event: Mapping[str, Any] | None,
        invoke: Callable[[], Any] | None = None,
        *,
        seq: int = 0,
    ) -> tuple[dict[str, Any], ObservationRecord]:
        if self.condition == "off":
            envelope, record = enforce_condition_boundary(
                "off", host, event, None, seq=seq
            )
            self.records.append(record)
            return envelope, record

        if (
            self.condition == "observe"
            and isinstance(event, Mapping)
            and event.get("kind") == "ack"
        ):
            self.ack_attempts_suppressed += 1
            canonical = _require_host(host)
            envelope = neutral_wire_envelope(canonical, event, seq=seq)
            record = ObservationRecord(
                host=canonical,
                event_name=_extract_event_name(event, canonical),
                condition="observe",
                proposed_delivery_ids=(),
                proposed_count=0,
                decision="ack_suppressed",
                suppressed_stop_block=False,
                suppressed_intervention=True,
            )
            self.records.append(record)
            return envelope, record

        raw = invoke() if invoke is not None else None
        envelope, record = enforce_condition_boundary(
            self.condition, host, event, raw, seq=seq
        )
        self.records.append(record)
        return envelope, record

    def observe_session_event(
        self,
        host: str,
        event: Mapping[str, Any] | None,
        invoke: Callable[[], Any],
        *,
        seq: int = 0,
    ) -> tuple[dict[str, Any], ObservationRecord]:
        return self.process(host, event, invoke, seq=seq)


__all__ = [
    "ObservationRecord",
    "ObserveModeAdapter",
    "enforce_condition_boundary",
    "neutral_wire_body",
    "neutral_wire_envelope",
    "sanitize_active_response",
]
