"""Pure-stdlib receipt parsing and fail-open diagnostics for user-plugin hooks.

The hook protocol and receipt helpers require only the Python standard library.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .hook_protocol import build_written_ack, sanitize_host_stdout

FAIL_OPEN_LOG_FILENAME: str = "fail_open.log"

__all__ = [
    "FAIL_OPEN_LOG_FILENAME",
    "WireReceipt",
    "extract_host_output",
    "parse_wire_receipt",
    "read_fail_open_events",
    "record_fail_open",
    "resolve_ack_delivery_ids",
    "sanitize_new_host_output",
    "summarize_fail_open",
]


def _dedupe_ids(value: Any) -> tuple[str, ...]:
    if not isinstance(value, (list, tuple)):
        return ()
    seen: set[str] = set()
    result: list[str] = []
    for item in value:
        if isinstance(item, str) and item and item not in seen:
            seen.add(item)
            result.append(item)
    return tuple(result)


@dataclass(frozen=True)
class WireReceipt:
    seq: int
    body: dict[str, Any]
    delivery_ids: tuple[str, ...]
    written_delivery_ids: tuple[str, ...] | None = None
    delivery_texts: dict[str, str] | None = None


def parse_wire_receipt(raw: Mapping[str, Any]) -> WireReceipt:
    if not isinstance(raw, Mapping):
        raise ValueError("invalid_response")
    error = raw.get("error")
    if isinstance(error, str) and error:
        raise ValueError(error)
    body = raw.get("body")
    if not isinstance(body, Mapping):
        raise ValueError("invalid_response")
    seq = raw.get("seq")
    if not isinstance(seq, int) or isinstance(seq, bool):
        seq = 0

    delivery_ids = _dedupe_ids(raw.get("delivery_ids"))

    written_delivery_ids: tuple[str, ...] | None
    if "written_delivery_ids" not in raw:
        written_delivery_ids = None
    else:
        raw_written = raw.get("written_delivery_ids")
        if isinstance(raw_written, (list, tuple)) and all(
            isinstance(item, str) and item for item in raw_written
        ):
            written_delivery_ids = _dedupe_ids(raw_written)
        else:
            # Malformed explicit field fails closed: confirm nothing.
            written_delivery_ids = ()

    delivery_texts: dict[str, str] | None
    raw_texts = raw.get("delivery_texts")
    if "delivery_texts" not in raw or raw_texts is None:
        delivery_texts = None
    elif isinstance(raw_texts, Mapping) and all(
        isinstance(key, str)
        and key
        and isinstance(value, str)
        and value
        for key, value in raw_texts.items()
    ):
        delivery_texts = dict(raw_texts)
    else:
        # Malformed explicit field signals present-but-unusable.
        delivery_texts = {}

    return WireReceipt(
        seq=seq,
        body=dict(body),
        delivery_ids=delivery_ids,
        written_delivery_ids=written_delivery_ids,
        delivery_texts=delivery_texts,
    )


def sanitize_new_host_output(
    host: str, event_name: str, body: Mapping[str, Any]
) -> dict[str, Any]:
    """Validate native output and keep block messages only on a denial."""
    output = sanitize_host_stdout(host, event_name, body)
    if host == "antigravity":
        if output.get("decision") != "deny":
            output.pop("reason", None)
        if output.get("injectSteps") == []:
            output.pop("injectSteps")
    elif host == "cursor":
        if output.get("permission") != "deny":
            output.pop("agent_message", None)
            output.pop("user_message", None)
        if not output.get("additional_context", "").strip():
            output.pop("additional_context", None)
    return output


def extract_host_output(
    host: str, hook_event_name: str, receipt: WireReceipt
) -> dict[str, Any]:
    host_norm = (host or "").strip().lower()
    event_name = (hook_event_name or "").strip()
    if host_norm in ("claude", "claude_code"):
        if event_name == "Stop":
            return {}
        output = receipt.body.get("output")
        return dict(output) if isinstance(output, Mapping) else {}
    if host_norm == "codex":
        output = (
            dict(receipt.body)
            if isinstance(receipt.body, Mapping)
            else {}
        )
        if event_name == "Stop" and output.get("decision") == "block":
            return {}
        return output
    if host_norm in ("antigravity", "cursor"):
        return sanitize_new_host_output(host_norm, event_name, receipt.body)
    return {}


def _extract_codex_written_surfaces(
    output: Mapping[str, Any],
) -> tuple[str | None, str | None, str | None]:
    deny_reason: str | None = None
    additional_context: str | None = None
    stop_reason: str | None = None
    specific = output.get("hookSpecificOutput")
    if isinstance(specific, Mapping):
        ev = specific.get("hookEventName")
        if ev == "PreToolUse" and specific.get("permissionDecision") == "deny":
            reason = specific.get("permissionDecisionReason")
            if isinstance(reason, str) and reason.strip():
                deny_reason = reason.strip()
        if isinstance(ev, str) and ev in {
            "PreToolUse",
            "PostToolUse",
            "UserPromptSubmit",
            "PostToolUseFailure",
        }:
            ctx = specific.get("additionalContext")
            if isinstance(ctx, str) and ctx.strip():
                additional_context = ctx.strip()
    if output.get("decision") == "block":
        reason = output.get("reason")
        if isinstance(reason, str) and reason.strip():
            stop_reason = reason.strip()
    return deny_reason, additional_context, stop_reason


def _text_matches_codex_surfaces(
    expected_text: str,
    deny_reason: str | None,
    additional_context: str | None,
    stop_reason: str | None,
) -> bool:
    expected = expected_text.strip()
    if not expected:
        return False
    if deny_reason is not None and expected == deny_reason:
        return True
    for surface in (additional_context, stop_reason):
        if surface is None:
            continue
        if expected == surface:
            return True
        paragraphs = [
            paragraph.strip()
            for paragraph in surface.split("\n\n")
            if paragraph.strip()
        ]
        for start in range(len(paragraphs)):
            for end in range(start, len(paragraphs)):
                if "\n\n".join(paragraphs[start : end + 1]) == expected:
                    return True
    return False


def _iter_strings(value: Any) -> list[str]:
    strings: list[str] = []
    stack: list[Any] = [value]
    while stack:
        current = stack.pop()
        if isinstance(current, str):
            strings.append(current)
        elif isinstance(current, Mapping):
            stack.extend(current.values())
        elif isinstance(current, (list, tuple)):
            stack.extend(current)
    return strings


def resolve_ack_delivery_ids(
    host: str, receipt: WireReceipt, written_stdout_text: str
) -> tuple[str, ...]:
    try:
        parsed = json.loads(written_stdout_text)
    except (ValueError, TypeError):
        return ()
    if not isinstance(parsed, dict) or not parsed:
        return ()

    valid_ids = _dedupe_ids(receipt.delivery_ids)
    if not valid_ids:
        return ()

    host_norm = (host or "").strip().lower()
    if host_norm in ("antigravity", "cursor"):
        # The receipt has no event name. Validate the flushed JSON against
        # the native event that can carry this delivery before matching IDs.
        if host_norm == "antigravity":
            event_name = "PreInvocation" if "injectSteps" in parsed else "PreToolUse"
        else:
            event_name = "postToolUse" if "additional_context" in parsed else "preToolUse"
        if sanitize_new_host_output(host_norm, event_name, parsed) != parsed:
            return ()
        wire = {"delivery_ids": valid_ids, "delivery_texts": receipt.delivery_texts}
        if receipt.written_delivery_ids is not None:
            wire["written_delivery_ids"] = receipt.written_delivery_ids
        ack = build_written_ack(host_norm, wire, parsed)
        return tuple(ack["event"]["delivery_ids"]) if ack is not None else ()

    if receipt.written_delivery_ids is not None:
        if len(receipt.written_delivery_ids) == 0:
            return ()
        allowed = set(receipt.written_delivery_ids)
        candidates = tuple(d for d in valid_ids if d in allowed)
        if not candidates:
            return ()
    else:
        candidates = tuple(valid_ids)

    if host_norm in ("claude", "claude_code"):
        if receipt.delivery_texts is not None:
            if not receipt.delivery_texts:
                return ()
            strings = _iter_strings(parsed)
            matched: list[str] = []
            for delivery_id in candidates:
                text = receipt.delivery_texts.get(delivery_id)
                if not isinstance(text, str) or not text.strip():
                    continue
                needle = text.strip()
                if any(needle in item for item in strings):
                    matched.append(delivery_id)
            return tuple(matched)
        return candidates

    if host_norm == "codex":
        deny_reason, additional_context, stop_reason = (
            _extract_codex_written_surfaces(parsed)
        )
        if (
            deny_reason is None
            and additional_context is None
            and stop_reason is None
        ):
            return ()
        if receipt.delivery_texts is not None:
            if not receipt.delivery_texts:
                return ()
            matched = []
            for delivery_id in candidates:
                text = receipt.delivery_texts.get(delivery_id)
                if not isinstance(text, str) or not text:
                    continue
                if _text_matches_codex_surfaces(
                    text, deny_reason, additional_context, stop_reason
                ):
                    matched.append(delivery_id)
            return tuple(matched)
        return candidates

    return ()


def record_fail_open(
    state_dir: Path,
    *,
    host: str,
    reason: str,
    latency_ms: float | None = None,
) -> None:
    record = {
        "ts": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "host": str(host),
        "reason": str(reason),
        "latency_ms": (
            round(float(latency_ms), 1)
            if latency_ms is not None
            else None
        ),
    }
    try:
        target = Path(state_dir) / FAIL_OPEN_LOG_FILENAME
        target.parent.mkdir(parents=True, exist_ok=True)
        with open(target, "a", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    except Exception:  # noqa: BLE001 - best-effort diagnostic
        return


def _parse_utc_ts(value: Any) -> datetime | None:
    if not isinstance(value, str):
        return None
    text = value.strip()
    if not text:
        return None
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def read_fail_open_events(
    state_dir: Path, *, since_ts: str | None = None
) -> list[dict[str, Any]]:
    target = Path(state_dir) / FAIL_OPEN_LOG_FILENAME
    if not target.is_file():
        return []
    since_dt = _parse_utc_ts(since_ts) if since_ts is not None else None
    events: list[dict[str, Any]] = []
    try:
        with open(target, encoding="utf-8") as handle:
            lines = handle.readlines()
    except (OSError, UnicodeDecodeError):
        return []
    for line in lines:
        if not line.strip():
            continue
        try:
            entry = json.loads(line)
        except (ValueError, TypeError):
            continue
        if not isinstance(entry, dict):
            continue
        if since_ts is not None:
            raw_ts = entry.get("ts")
            if not isinstance(raw_ts, str):
                continue
            if since_dt is not None:
                entry_dt = _parse_utc_ts(raw_ts)
                if entry_dt is not None:
                    if entry_dt < since_dt:
                        continue
                elif raw_ts < since_ts:
                    continue
            elif raw_ts < since_ts:
                continue
        events.append(entry)
    return events


def summarize_fail_open(
    state_dir: Path, *, since_ts: str | None = None
) -> dict[str, Any]:
    events = read_fail_open_events(state_dir, since_ts=since_ts)
    by_host: dict[str, int] = {}
    by_reason: dict[str, int] = {}
    for entry in events:
        host = entry.get("host")
        if isinstance(host, str):
            by_host[host] = by_host.get(host, 0) + 1
        reason = entry.get("reason")
        if isinstance(reason, str):
            by_reason[reason] = by_reason.get(reason, 0) + 1
    return {
        "total": len(events),
        "by_host": by_host,
        "by_reason": by_reason,
    }
