"""Standard-library wire and stdout contracts for product command hooks."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator, Mapping
from typing import Any, Final

HOOK_CLIENT_HOSTS: Final[tuple[str, ...]] = ("claude", "codex", "antigravity", "cursor")

_STOP_EVENTS = {"Stop", "SubagentStop"}
_ANTIGRAVITY_INJECTION_EVENTS = {"PreInvocation", "SessionStart", "PostInvocation"}
_CURSOR_PRE_EVENTS = {"preToolUse", "beforeShellExecution", "beforeMCPExecution", "beforeReadFile"}


def neutral_stdout_for_host(host: str) -> str:
    return "{}\n"


def extract_event_name(host: str, payload: Mapping[str, Any]) -> str:
    if host == "antigravity":
        name = payload.get("hookEventName") or payload.get("hook_event_name")
    else:
        name = payload.get("hook_event_name") or payload.get("event")
    return str(name or "")


def _extract_actor(payload: Mapping[str, Any]) -> str | None:
    for key in ("agent_id", "subagent_id", "agent"):
        actor = payload.get(key)
        if isinstance(actor, Mapping):
            actor = actor.get("id") or actor.get("agent_id") or actor.get("subagent_id")
        if isinstance(actor, str) and actor.strip():
            return actor.strip()
    return None


def encode_wire_event(
    host: str, payload: Mapping[str, Any], *, event_hint: str | None = None
) -> dict[str, Any]:
    if host not in HOOK_CLIENT_HOSTS:
        raise ValueError("unsupported_hook_host")

    if event_hint is not None:
        event_name = event_hint
    elif host in ("claude", "codex"):
        # These wire IDs historically use only the native snake_case field.
        event_name = str(payload.get("hook_event_name") or "")
    else:
        event_name = extract_event_name(host, payload)

    canonical = json.dumps(dict(payload), sort_keys=True, ensure_ascii=False, default=str)
    digest = hashlib.sha256(
        canonical.encode("utf-8", "strict" if host == "codex" else "surrogatepass")
    ).hexdigest()
    session_id = str(payload.get("session_id") or "")
    event: dict[str, Any] = {"hook_event_name": event_name, "payload": dict(payload)}

    if host == "claude":
        event.update(kind="hook", event_id=f"claude:{digest[:32]}", session_id=session_id)
    elif host == "codex":
        actor = _extract_actor(payload)
        tool_use_id = payload.get("tool_use_id")
        turn_id = payload.get("turn_id")
        if isinstance(tool_use_id, str) and tool_use_id.strip():
            call = tool_use_id.strip()
        elif isinstance(turn_id, str) and turn_id.strip():
            call = f"{turn_id.strip()}:{digest[:12]}"
        else:
            call = digest[:12]
        scope = f"{session_id}:{actor}" if actor is not None else session_id
        event.update(event_id=f"codex:{scope}:{event_name}:{call}", digest=digest, epoch=0)
        if session_id.strip():
            event["session_id"] = session_id
        if actor is not None:
            event["actor"] = actor
    else:
        session_key = "conversationId" if host == "antigravity" else "conversation_id"
        conversation = payload.get(session_key)
        if isinstance(conversation, str) and conversation.strip():
            session_id = conversation.strip()
        event.update(
            kind="hook",
            event_id=f"{host}:{session_id}:{event_name}:{digest[:32]}",
            session_id=session_id,
            digest=digest,
        )
        if host == "antigravity":
            aliases = {"transcript_path": "transcriptPath", "model": "modelName"}
        else:
            aliases = {"parent_session_id": "parent_conversation_id"}
            actor = _extract_actor(payload)
            if actor is not None:
                event["actor"] = actor
        for target, source in aliases.items():
            value = payload.get(source)
            if isinstance(value, str) and value.strip():
                event[target] = value

    return {"host": host, "event": event}


def _valid_inject_step(step: Any) -> bool:
    if not isinstance(step, dict) or len(step) != 1:
        return False
    kind, value = next(iter(step.items()))
    if kind in ("userMessage", "ephemeralMessage"):
        return isinstance(value, str)
    if not isinstance(value, dict):
        return False
    if kind == "systemMessage":
        return (
            value.keys() <= {"systemMessage", "metadata"}
            and isinstance(value.get("systemMessage"), str)
            and isinstance(value.get("metadata", {}), dict)
        )
    return (
        kind == "errorMessage"
        and value.keys() == {"userMessage"}
        and isinstance(value["userMessage"], str)
    )


def _valid_antigravity_output(event_name: str, output: dict[str, Any]) -> bool:
    if event_name == "PreToolUse":
        if output.keys() - {"decision", "reason", "permissionOverrides", "overwrite"}:
            return False
        overrides = output.get("permissionOverrides", [])
        return (
            output.get("decision", "allow") in ("allow", "deny", "ask", "force_ask")
            and isinstance(output.get("reason", ""), str)
            and isinstance(overrides, list)
            and all(isinstance(override, str) for override in overrides)
            and isinstance(output.get("overwrite", {}), dict)
        )
    if event_name in _ANTIGRAVITY_INJECTION_EVENTS:
        if output.keys() - {"injectSteps", "terminationBehavior"}:
            return False
        steps = output.get("injectSteps", [])
        behavior = output.get("terminationBehavior", "")
        allowed = ("", "terminate", "force_continue") if event_name == "PostInvocation" else ("", "terminate")
        return (
            isinstance(steps, list)
            and all(_valid_inject_step(step) for step in steps)
            and behavior in allowed
        )
    return False


def _valid_cursor_output(event_name: str, output: dict[str, Any]) -> bool:
    if event_name in _CURSOR_PRE_EVENTS:
        return (
            output.keys() <= {"permission", "agent_message", "user_message", "updated_input"}
            and output.get("permission", "allow") in ("allow", "deny", "ask")
            and isinstance(output.get("agent_message", ""), str)
            and isinstance(output.get("user_message", ""), str)
            and isinstance(output.get("updated_input", {}), dict)
        )
    return (
        event_name == "postToolUse"
        and output.keys() == {"additional_context"}
        and isinstance(output["additional_context"], str)
    )


def sanitize_host_stdout(
    host: str, native_event_name: str, response_payload: Mapping[str, Any]
) -> dict[str, Any]:
    """Extract legacy response bodies or validate the new hosts' native output."""
    if not isinstance(response_payload, Mapping):
        return {}
    if host == "claude":
        if native_event_name in _STOP_EVENTS:
            return {}
        output = response_payload.get("output")
        return dict(output) if isinstance(output, dict) else {}
    if host == "codex":
        if native_event_name in _STOP_EVENTS and response_payload.get("decision") == "block":
            return {}
        return dict(response_payload)

    output = dict(response_payload)
    if host == "antigravity":
        valid = _valid_antigravity_output(native_event_name, output)
    elif host == "cursor":
        valid = _valid_cursor_output(native_event_name, output)
    else:
        return {}
    if not valid:
        return {}
    try:
        json.dumps(output, ensure_ascii=False, allow_nan=False).encode("utf-8")
    except (TypeError, ValueError, OverflowError, RecursionError):
        return {}
    return output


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
    return any(
        _matches_context(expected, surface)
        for surface in (additional_context, stop_reason)
        if surface is not None
    )


def _matches_context(expected: str, surface: str) -> bool:
    if expected == surface:
        return True
    paragraphs = [part.strip() for part in surface.split("\n\n") if part.strip()]
    return any(
        "\n\n".join(paragraphs[start:end]) == expected
        for start in range(len(paragraphs))
        for end in range(start + 1, len(paragraphs) + 1)
    )


def _receipt_delivery_ids(
    wire_response: Mapping[str, Any],
) -> tuple[tuple[str, ...], Mapping[str, str] | None]:
    ids = _dedupe_ids(wire_response.get("delivery_ids"))
    if "written_delivery_ids" in wire_response:
        written = wire_response["written_delivery_ids"]
        if not isinstance(written, (list, tuple)) or not all(
            isinstance(item, str) and item for item in written
        ):
            return (), None
        allowed = set(written)
        ids = tuple(delivery_id for delivery_id in ids if delivery_id in allowed)

    texts = wire_response.get("delivery_texts")
    if texts is not None and (
        not isinstance(texts, Mapping)
        or not all(
            isinstance(key, str) and key and isinstance(value, str) and value
            for key, value in texts.items()
        )
    ):
        return (), None
    return ids, texts


def _new_host_receipt_surfaces(
    host: str, output: Mapping[str, Any],
) -> tuple[bool, list[str]]:
    if host == "antigravity":
        steps = output.get("injectSteps")
        if isinstance(steps, list) and steps and all(_valid_inject_step(step) for step in steps):
            messages = []
            for step in steps:
                kind, value = next(iter(step.items()))
                if kind == "systemMessage":
                    messages.append(value["systemMessage"])
                elif kind == "errorMessage":
                    messages.append(value["userMessage"])
                else:
                    messages.append(value)
            return True, messages
        denied = output.get("decision") == "deny"
        texts = [output.get("reason")] if denied else []
    else:
        context = output.get("additional_context")
        if isinstance(context, str) and context.strip():
            return True, [context]
        denied = output.get("permission") == "deny"
        texts = [output.get("agent_message"), output.get("user_message")] if denied else []
    return denied, [text for text in texts if isinstance(text, str) and text.strip()]


def iter_written_acks(
    host: str, wire_response: Mapping[str, Any], rendered_payload: Mapping[str, Any]
) -> Iterator[dict[str, Any]]:
    """Yield wire ACKs after a successful flush. ``event`` carries the request identity."""
    error = wire_response.get("error")
    if host not in HOOK_CLIENT_HOSTS or not rendered_payload or (isinstance(error, str) and error):
        return
    ids, texts = _receipt_delivery_ids(wire_response)
    if not ids:
        return
    event = wire_response.get("event")
    source = event if isinstance(event, Mapping) else wire_response
    event_id = source.get("event_id", "")
    session_id = source.get("session_id", "")
    actor = source.get("actor")
    if host == "codex" and "session_id" not in source:
        payload = source.get("payload")
        if isinstance(payload, Mapping):
            session_id = str(payload.get("session_id") or "")

    if host == "claude":
        if texts is not None:
            strings = _iter_strings(rendered_payload)
            ids = tuple(
                delivery_id for delivery_id in ids
                if (needle := texts.get(delivery_id, "").strip())
                and any(needle in text for text in strings)
            )
    elif host == "codex":
        surfaces = _extract_codex_written_surfaces(rendered_payload)
        if not any(surfaces):
            return
        if texts is not None:
            ids = tuple(
                delivery_id for delivery_id in ids
                if _text_matches_codex_surfaces(texts.get(delivery_id, ""), *surfaces)
            )
    else:
        actionable, messages = _new_host_receipt_surfaces(host, rendered_payload)
        if not actionable:
            return
        if texts is not None:
            ids = tuple(
                delivery_id for delivery_id in ids
                if (expected := texts.get(delivery_id, "").strip())
                and any(_matches_context(expected, message.strip()) for message in messages)
            )
    if not ids:
        return

    stdout = json.dumps(dict(rendered_payload), ensure_ascii=False) + "\n"
    if host == "codex":
        prefix = f"codex-ack:{session_id}"
        if actor is not None:
            prefix += f":{actor}"
        for delivery_id in ids:
            bound_text = texts[delivery_id] if texts else stdout
            digest = hashlib.sha256(bound_text.encode("utf-8", "surrogatepass")).hexdigest()[:32]
            ack = {
                "kind": "ack",
                "event_id": f"{prefix}:{delivery_id}:written",
                "session_id": session_id,
                "delivery_id": delivery_id,
                "delivery_ids": [delivery_id],
                "stage": "written",
                "evidence_id": f"codex-out:{digest}:{delivery_id}",
            }
            if actor is not None:
                ack["actor"] = actor
            yield {"host": host, "event": ack}
        return

    digest = hashlib.sha256(stdout.encode("utf-8", "surrogatepass")).hexdigest()[:32]
    ack = {
        "kind": "ack",
        "event_id": f"{host}-ack:{event_id}:{digest[:12]}",
        "session_id": session_id,
        "delivery_ids": list(ids),
        "written": True,
        "stage": "written",
        "evidence_id": f"{host}-out:{digest}",
    }
    if host != "claude" and actor is not None:
        ack["actor"] = actor
    if len(ids) == 1:
        ack["delivery_id"] = ids[0]
    yield {"host": host, "event": ack}


def build_written_ack(
    host: str, wire_response: Mapping[str, Any], rendered_payload: Mapping[str, Any]
) -> dict[str, Any] | None:
    """Build one written ACK. Codex callers use the iterator for multiple deliveries."""
    return next(iter_written_acks(host, wire_response, rendered_payload), None)


