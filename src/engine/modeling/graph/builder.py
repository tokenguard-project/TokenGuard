"""Graph builder: normalizes OTel spans and logs into BehaviorNode objects.

Implements Tasks T5 (log normalization) and T6 (span normalization + strong-key
merging) from the causal-behavior-graph implementation plan.
"""

from __future__ import annotations

import hashlib
import json
import logging
from collections import defaultdict
from copy import deepcopy
from pathlib import Path
from typing import Any

from sqlalchemy.orm import Session

from src.engine.modeling.graph.edges import CausalEdge, CausalGraph
from src.engine.modeling.graph.extractors import extract_log_fields
from src.engine.modeling.graph.nodes import (
    BehaviorNode,
    NodeKind,
    NodeStatus,
    SourceRef,
)
from src.engine.modeling.graph.storage import replace_session_graph
from src.engine.modeling.graph.weighter import SemanticJudge, semantic_weight
from src.engine.modeling.tool_action_identity import extract_tool_action
from src.engine.platform.storage.models import OtelLog, OtelSpan

_logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Mapping tables
# ---------------------------------------------------------------------------

# Log event.name → (NodeKind, id_prefix, field_name_on_ExtractedLogFields)
_LOG_EVENT_MAP: dict[str, tuple[NodeKind, str, str]] = {
    "user_prompt": ("prompt", "prompt", "prompt_id"),
    "tool_decision": ("tool_decision", "tool_decision", "tool_use_id"),
    "tool_result": ("tool_result", "tool_result", "tool_use_id"),
    "api_request": ("llm_decision", "llm_decision", "request_id"),
    "api_error": ("error_event", "error", "event_sequence"),
    "internal_error": ("error_event", "error", "event_sequence"),
    "api_refusal": ("error_event", "error", "event_sequence"),
    "compaction": ("lifecycle_event", "lifecycle", "event_sequence"),
    "auth": ("lifecycle_event", "lifecycle", "event_sequence"),
    "permission_mode_changed": ("lifecycle_event", "lifecycle", "event_sequence"),
    "session.state": ("lifecycle_event", "lifecycle", "event_sequence"),
    "feedback_survey": ("feedback_event", "feedback", "event_sequence"),
    "skill_activated": ("lifecycle_event", "lifecycle", "event_sequence"),
    # Change 4: mandatory log-only event types per spec §2.5 / §2.2.
    "hook_registered": ("lifecycle_event", "lifecycle", "event_sequence"),
    "hook_execution_start": ("hook", "hook", "event_sequence"),
    "hook_execution_complete": ("hook", "hook", "event_sequence"),
    "hook_plugin_metrics": ("lifecycle_event", "lifecycle", "event_sequence"),
    "plugin_loaded": ("lifecycle_event", "lifecycle", "event_sequence"),
    "plugin_installed": ("lifecycle_event", "lifecycle", "event_sequence"),
    "mcp_server_connection": ("lifecycle_event", "lifecycle", "event_sequence"),
    "at_mention": ("lifecycle_event", "lifecycle", "event_sequence"),
    "api_retries_exhausted": ("error_event", "error", "event_sequence"),
    "api_request_body": ("lifecycle_event", "api_request_body", "request_id"),
}

# Span span_name → (NodeKind, id_prefix)
_SPAN_NAME_MAP: dict[str, tuple[NodeKind, str]] = {
    "claude_code.interaction": ("prompt", "prompt"),
    "claude_code.llm_request": ("llm_decision", "llm_decision"),
    "claude_code.tool": ("tool_execution", "tool_execution"),
    "claude_code.tool.execution": ("tool_execution", "tool_execution"),
    "claude_code.tool.blocked_on_user": ("permission_wait", "permission_wait"),
    "claude_code.hook": ("hook", "hook"),
}

# Strong-key merge groups: entity_key_name → {NodeKind values that participate}
_MERGE_GROUPS: dict[str, set[NodeKind]] = {
    "tool_use_id": {"tool_decision", "tool_result"},
    "request_id": {"llm_decision"},
    "prompt_id": {"prompt"},
    "span_id": {"prompt"},
}

_MERGE_KEY_NAMES = ("tool_use_id", "request_id", "prompt_id", "span_id")


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _get_attr(source: Any, name: str, default: Any = None) -> Any:
    """Duck-type attribute (ORM) or key (dict) access."""
    if isinstance(source, dict):
        return source.get(name, default)
    return getattr(source, name, default)


def _json_dict(value: Any) -> dict[str, Any]:
    """Return *value* as a JSON-like dict, or ``{}`` when unavailable."""
    if isinstance(value, dict):
        return deepcopy(value)
    if isinstance(value, str):
        if not value or value == "null":
            return {}
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError:
            return {}
        return parsed if isinstance(parsed, dict) else {}
    return {}


def _tool_result_hash(value: Any) -> str | None:
    """Return a deterministic digest for an OTel tool result body.

    Claude Code telemetry uses either ``content`` or ``output`` in the
    ``log_body_json`` object. Text is hashed as-is; structured JSON is
    serialized canonically so equivalent object key ordering does not change
    the evidence. Missing or malformed result payloads deliberately produce
    no hash rather than fabricated evidence.
    """
    body = _json_dict(value)
    if not body:
        return None

    if "content" in body:
        field = "content"
    elif "output" in body:
        field = "output"
    else:
        _logger.warning(
            "OTel tool_result body has no content/output field; result hash omitted"
        )
        return None

    payload = body[field]
    if payload is None:
        _logger.warning(
            "OTel tool_result %s field is null; result hash omitted", field
        )
        return None
    if isinstance(payload, str):
        encoded = payload.encode("utf-8")
    else:
        try:
            canonical = json.dumps(
                payload,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            )
        except (TypeError, ValueError):
            _logger.warning(
                "OTel tool_result %s field is not JSON-serializable; result hash omitted",
                field,
            )
            return None
        encoded = canonical.encode("utf-8")

    return hashlib.sha256(b"v1\x00" + encoded).hexdigest()


_RESULT_EXCERPT_MAX_CHARS = 2048


def _tool_result_excerpt(value: Any) -> tuple[str, bool] | None:
    """Return ``(excerpt, truncated)`` for a tool result body's text.

    Reads the same ``content``/``output`` field ``_tool_result_hash`` does.
    Only text is excerpted: a string, or a list of ``{"type": "text"}``
    blocks joined by newlines; anything else (and a missing/null field) is
    unknown and yields ``None``.  An empty string is an observed empty
    output.  Longer text is cut back to the last complete line within the
    bound -- never spliced from head and tail -- so a rule reading lines
    never sees a line that was not in the output.
    """
    body = _json_dict(value)
    field = "content" if "content" in body else "output" if "output" in body else None
    if field is None:
        return None
    payload = body[field]
    if isinstance(payload, list) and payload and all(
        isinstance(block, dict)
        and block.get("type") == "text"
        and isinstance(block.get("text"), str)
        for block in payload
    ):
        payload = "\n".join(block["text"] for block in payload)
    if not isinstance(payload, str):
        return None
    if len(payload) <= _RESULT_EXCERPT_MAX_CHARS:
        return payload, False
    if payload[_RESULT_EXCERPT_MAX_CHARS] == "\n":
        return payload[:_RESULT_EXCERPT_MAX_CHARS], True
    cut = payload.rfind("\n", 0, _RESULT_EXCERPT_MAX_CHARS)
    return (payload[:cut] if cut >= 0 else ""), True


def _set_result_excerpt(entity_keys: dict[str, str], value: Any) -> None:
    """Store the bounded excerpt of *value* in *entity_keys* when known."""
    excerpt = _tool_result_excerpt(value)
    if excerpt is not None:
        entity_keys["result_excerpt"] = excerpt[0]
        entity_keys["result_excerpt_truncated"] = "true" if excerpt[1] else "false"


def _tool_output_result_hash(attributes: Any) -> str | None:
    """Hash a tool span's ``tool.output`` event payload for result evidence.

    Real-machine ``tool_result`` log records often carry an empty body while
    the payload lives in the tool span's ``tool.output`` event, under
    ``output`` (Bash-style) or ``content`` (Read/Write-style).  Hashing that
    field here yields the same digest ``_tool_result_hash`` would compute for
    the same text in a log body, so ``_detect_zero_info_repeat`` keeps one
    equality domain.  Absent or null payloads deliberately produce no hash.
    """
    body = _json_dict(attributes)
    field = "content" if "content" in body else "output" if "output" in body else None
    if field is None or body.get(field) is None:
        return None
    return _tool_result_hash(body)


def _span_tool_output_index(spans: list[Any]) -> dict[str, Any]:
    """Map *tool_use_id* → the tool span's ``tool.output`` event attributes.

    ``tool_result`` log records point at the *interaction* span rather than at
    the tool span, so the linkage runs through the shared ``tool_use_id``:
    each ``claude_code.tool`` span carries its ``tool_use_id`` in its
    attributes and keeps the result payload in a ``tool.output`` event.
    ``events_json`` may arrive as a decoded list or as a JSON string; both
    shapes are accepted.  The first ``tool.output`` event wins and spans
    without one are simply absent from the index.
    """
    index: dict[str, Any] = {}
    for span in spans:
        span_attrs = _get_attr(span, "attributes_json")
        if not isinstance(span_attrs, dict):
            continue
        tool_use_id = str(span_attrs.get("tool_use_id") or "")
        if not tool_use_id or tool_use_id in index:
            continue
        events = _get_attr(span, "events_json")
        if isinstance(events, str):
            try:
                events = json.loads(events)
            except json.JSONDecodeError:
                continue
        if not isinstance(events, list):
            continue
        for event in events:
            if not isinstance(event, dict) or event.get("name") != "tool.output":
                continue
            attributes = event.get("attributes")
            if isinstance(attributes, dict):
                index[tool_use_id] = attributes
            break
    return index


def _copy_span_record(span: Any) -> dict[str, Any]:
    fields = (
        "id",
        "trace_id",
        "span_id",
        "parent_span_id",
        "span_name",
        "span_kind",
        "start_time_unix_nano",
        "end_time_unix_nano",
        "status_code",
        "status_message",
        "attributes_json",
        "resource_attributes_json",
        "dropped_attributes_count",
        "events_json",
        "session_id",
    )
    record = {field: _get_attr(span, field) for field in fields}
    record["attributes_json"] = _json_dict(record.get("attributes_json"))
    record["resource_attributes_json"] = _json_dict(record.get("resource_attributes_json"))
    events = record.get("events_json")
    record["events_json"] = deepcopy(events) if isinstance(events, list) else events
    return record


def _copy_log_record(log: Any) -> dict[str, Any]:
    fields = (
        "id",
        "trace_id",
        "span_id",
        "event_id",
        "event_sequence",
        "session_id",
        "log_body_json",
        "severity_text",
        "severity_number",
        "attributes_json",
        "resource_attributes_json",
        "time_unix_nano",
        "observed_time_unix_nano",
    )
    record = {field: _get_attr(log, field) for field in fields}
    record["attributes_json"] = _json_dict(record.get("attributes_json"))
    record["resource_attributes_json"] = _json_dict(record.get("resource_attributes_json"))
    record["log_body_json"] = _json_dict(record.get("log_body_json"))
    return record


def _parse_json_payload(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return deepcopy(value)
    if not isinstance(value, str) or not value:
        return {}
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError:
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _load_official_body_payload(log: dict[str, Any]) -> dict[str, Any]:
    """Load Claude Code raw-body payload from ``body`` or ``body_ref`` attrs."""
    attrs = _get_attr(log, "attributes_json") or {}
    if not isinstance(attrs, dict):
        return {}

    inline = _parse_json_payload(attrs.get("body"))
    if inline:
        return inline

    body_ref = attrs.get("body_ref")
    if not isinstance(body_ref, str) or not body_ref:
        return {}
    try:
        raw = Path(body_ref).read_text(encoding="utf-8")
    except OSError:
        return {}
    return _parse_json_payload(raw)


def _event_name_from_log(log: dict[str, Any]) -> str | None:
    attrs = _get_attr(log, "attributes_json") or {}
    return attrs.get("event.name") if isinstance(attrs, dict) else None


def _event_sequence_value(log: dict[str, Any]) -> int:
    seq = _get_attr(log, "event_sequence")
    if seq is None:
        attrs = _get_attr(log, "attributes_json") or {}
        if isinstance(attrs, dict):
            seq = attrs.get("event.sequence")
    try:
        return int(seq)
    except (TypeError, ValueError):
        return 0


def _tool_result_refs_from_messages(messages: list[Any]) -> set[str]:
    """Extract consumed tool_use_ids from Anthropic request messages."""
    refs: set[str] = set()
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        content = msg.get("content")
        if isinstance(content, list):
            for block in content:
                if not isinstance(block, dict):
                    continue
                if block.get("type") != "tool_result" and "tool_use_id" not in block:
                    continue
                tid_ref = block.get("tool_use_id")
                if tid_ref:
                    refs.add(str(tid_ref))
        else:
            tid_ref = msg.get("tool_use_id")
            if tid_ref:
                refs.add(str(tid_ref))
    return refs


def _same_api_body_context(api_log: dict[str, Any], body_log: dict[str, Any]) -> bool:
    """Whether a raw-body event belongs to an api_request log."""
    for field in ("trace_id", "span_id"):
        left = _get_attr(api_log, field)
        right = _get_attr(body_log, field)
        if left and right and left != right:
            return False

    api_attrs = _get_attr(api_log, "attributes_json") or {}
    body_attrs = _get_attr(body_log, "attributes_json") or {}
    if isinstance(api_attrs, dict) and isinstance(body_attrs, dict):
        api_prompt = api_attrs.get("prompt.id")
        body_prompt = body_attrs.get("prompt.id")
        if api_prompt and body_prompt and api_prompt != body_prompt:
            return False
    return True


def _normalize_graph_inputs(
    spans: list[Any],
    logs: list[Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Normalize real Claude Code OTel shapes into builder-friendly records.

    Official raw-body telemetry arrives as standalone ``api_request_body`` /
    ``api_response_body`` logs with payloads in ``attributes_json.body`` or
    ``attributes_json.body_ref``.  The builder's body-dependent rules consume
    the corresponding ``api_request.log_body_json``.  This function bridges
    that shape mismatch in memory only.

    It also synthesizes an in-memory request_id when Claude Code omits the
    response header id, pairing api_request logs with llm_request spans by
    trace + parent interaction span + order.
    """
    norm_spans = [_copy_span_record(span) for span in spans]
    norm_logs = [_copy_log_record(log) for log in logs]

    # Preserve user prompt text in log_body_json so prompt-sourced dataflow
    # rules can use the official log attribute shape too.
    for log in norm_logs:
        if _event_name_from_log(log) != "user_prompt":
            continue
        attrs = log.get("attributes_json") or {}
        prompt_text = attrs.get("prompt") if isinstance(attrs, dict) else None
        if prompt_text and not log.get("log_body_json"):
            log["log_body_json"] = {"text": prompt_text}

    request_body_logs = [
        log for log in norm_logs if _event_name_from_log(log) == "api_request_body"
    ]
    response_body_logs = [
        log for log in norm_logs if _event_name_from_log(log) == "api_response_body"
    ]
    api_logs = [log for log in norm_logs if _event_name_from_log(log) == "api_request"]

    for api_log in api_logs:
        api_seq = _event_sequence_value(api_log)
        existing_body = api_log.get("log_body_json")
        combined: dict[str, Any] = dict(existing_body) if isinstance(existing_body, dict) else {}

        prior_requests = [
            log
            for log in request_body_logs
            if _event_sequence_value(log) <= api_seq and _same_api_body_context(api_log, log)
        ]
        following_responses = [
            log
            for log in response_body_logs
            if _event_sequence_value(log) >= api_seq and _same_api_body_context(api_log, log)
        ]

        if prior_requests and "messages" not in combined:
            request_body = _load_official_body_payload(
                max(prior_requests, key=_event_sequence_value)
            )
            messages = request_body.get("messages")
            if isinstance(messages, list):
                combined["messages"] = messages

        if following_responses and "content" not in combined:
            response_body = _load_official_body_payload(
                min(following_responses, key=_event_sequence_value)
            )
            content = response_body.get("content")
            if isinstance(content, list):
                combined["content"] = content

        if combined:
            api_log["log_body_json"] = combined

    llm_by_parent: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for span in norm_spans:
        if span.get("span_name") != "claude_code.llm_request":
            continue
        key = (str(span.get("trace_id") or ""), str(span.get("parent_span_id") or ""))
        llm_by_parent.setdefault(key, []).append(span)
    for group in llm_by_parent.values():
        group.sort(key=lambda span: span.get("start_time_unix_nano") or 0)

    api_by_parent: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for log in api_logs:
        key = (str(log.get("trace_id") or ""), str(log.get("span_id") or ""))
        api_by_parent.setdefault(key, []).append(log)
    for group in api_by_parent.values():
        group.sort(key=_event_sequence_value)

    for key, api_group in api_by_parent.items():
        llm_group = llm_by_parent.get(key, [])
        for idx, api_log in enumerate(api_group):
            api_attrs = api_log.setdefault("attributes_json", {})
            if not isinstance(api_attrs, dict):
                continue
            llm_span = llm_group[idx] if idx < len(llm_group) else None
            llm_attrs = (
                llm_span.setdefault("attributes_json", {})
                if llm_span is not None
                else None
            )
            if llm_attrs is not None and not isinstance(llm_attrs, dict):
                llm_attrs = {}
                llm_span["attributes_json"] = llm_attrs

            request_id = api_attrs.get("request_id")
            if not request_id and isinstance(llm_attrs, dict):
                request_id = llm_attrs.get("request_id")
            if not request_id and (llm_span is not None or api_log.get("log_body_json")):
                request_id = (
                    f"synthetic:{api_log.get('session_id') or ''}:"
                    f"{api_log.get('trace_id') or ''}:{_event_sequence_value(api_log)}"
                )

            if request_id:
                api_attrs["request_id"] = str(request_id)
                if isinstance(llm_attrs, dict):
                    llm_attrs["request_id"] = str(request_id)

            prompt_id = api_attrs.get("prompt.id")
            if prompt_id and isinstance(llm_attrs, dict):
                llm_attrs.setdefault("prompt.id", str(prompt_id))

    norm_logs.extend(_recover_orphan_tool_calls(norm_spans, norm_logs))
    return norm_spans, norm_logs


_UNNAMED_TOOLS = frozenset({"", "unknown"})


def _call_candidate(
    *,
    source: str,
    trace: str,
    tool_name: Any,
    tool_input: Any,
    when: Any,
    prompt_id: Any,
    ref_type: str,
    ref_id: Any,
) -> dict[str, Any] | None:
    """One piece of evidence for a call's identity, or ``None`` if incomplete."""
    name = str(tool_name or "").strip()
    payload = _parse_json_payload(tool_input)
    if name in _UNNAMED_TOOLS or not payload:
        return None
    return {
        "source": source,
        "trace": trace,
        "tool_name": name,
        "tool_input": payload,
        "when": when,
        "prompt_id": str(prompt_id) if prompt_id else None,
        "ref_type": ref_type,
        "ref_id": str(ref_id or ""),
    }


def _span_call_candidates(spans: list[dict[str, Any]]) -> dict[tuple[str, str], list[dict]]:
    """(session, tool_use_id) -> identities a real tool span records."""
    found: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for span in spans:
        attrs = span.get("attributes_json") or {}
        tool_use_id = attrs.get("tool_use_id") if isinstance(attrs, dict) else None
        if not tool_use_id:
            continue
        tool_input = attrs.get("tool_input") or attrs.get("tool_parameters")
        if not tool_input:
            for event in span.get("events_json") or []:
                if isinstance(event, dict) and event.get("name") == "tool.output":
                    event_attrs = event.get("attributes") or {}
                    if isinstance(event_attrs, dict):
                        tool_input = event_attrs.get("tool_input")
                    break
        candidate = _call_candidate(
            source="span",
            trace=str(span.get("trace_id") or ""),
            tool_name=attrs.get("tool_name"),
            tool_input=tool_input,
            when=span.get("start_time_unix_nano"),
            prompt_id=attrs.get("prompt.id"),
            ref_type="otel_span",
            ref_id=span.get("span_id"),
        )
        if candidate is not None:
            found[(str(span.get("session_id") or ""), str(tool_use_id))].append(candidate)
    return found


def _api_call_candidates(logs: list[dict[str, Any]]) -> dict[tuple[str, str], list[dict]]:
    """(session, tool_use_id) -> identities a raw API response's tool_use block records."""
    found: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for log in logs:
        if _event_name_from_log(log) != "api_request":
            continue
        body = log.get("log_body_json")
        content = body.get("content") if isinstance(body, dict) else None
        if not isinstance(content, list):
            continue
        attrs = log.get("attributes_json") or {}
        for block in content:
            if not isinstance(block, dict) or block.get("type") != "tool_use":
                continue
            if not block.get("id"):
                continue
            candidate = _call_candidate(
                source="api_response_body",
                trace=str(log.get("trace_id") or ""),
                tool_name=block.get("name"),
                tool_input=block.get("input"),
                when=log.get("time_unix_nano"),
                prompt_id=attrs.get("prompt.id") if isinstance(attrs, dict) else None,
                ref_type="api_body",
                ref_id=log.get("id") or log.get("log_id"),
            )
            if candidate is not None:
                found[(str(log.get("session_id") or ""), str(block["id"]))].append(candidate)
    return found


def _recover_orphan_tool_calls(
    spans: list[dict[str, Any]], logs: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Restore the decision record of a tool_result whose call was not logged.

    Evidence is tried in a fixed order and the first source that has any
    evidence decides: the same call's real span, then the same id's
    ``tool_use`` block in a raw API response, then the result's own complete
    tool name and input (a derived call placed at the observation time, which
    proves the call happened but not that it could have been stopped).  The
    deciding source must name exactly one identity, in the result's own trace,
    agreeing with any tool name the result already carries; conflicting,
    cross-trace or incomplete evidence leaves the result orphaned.  A real
    decision is never replaced, and nothing is borrowed from a neighbouring
    call.  The result's missing name/input are filled from the same evidence
    so the existing feedback rule reads it; its own values are never replaced.
    """
    decisions: set[tuple[str, str, str]] = set()
    decision_ids: dict[tuple[str, str], set[str]] = defaultdict(set)
    for log in logs:
        attrs = log.get("attributes_json") or {}
        if _event_name_from_log(log) != "tool_decision" or not isinstance(attrs, dict):
            continue
        if not attrs.get("tool_use_id"):
            continue
        session = str(log.get("session_id") or "")
        trace = str(log.get("trace_id") or "")
        decisions.add((session, trace, str(attrs["tool_use_id"])))
        decision_ids[(session, str(attrs["tool_use_id"]))].add(trace)

    span_candidates = _span_call_candidates(spans)
    api_candidates = _api_call_candidates(logs)
    recovered: list[dict[str, Any]] = []
    for log in logs:
        attrs = log.get("attributes_json") or {}
        if _event_name_from_log(log) != "tool_result" or not isinstance(attrs, dict):
            continue
        tool_use_id = str(attrs.get("tool_use_id") or "")
        if not tool_use_id:
            continue
        session = str(log.get("session_id") or "")
        trace = str(log.get("trace_id") or "")
        if (session, trace, tool_use_id) in decisions or decision_ids.get(
            (session, tool_use_id)
        ):
            continue  # a real decision exists (here, or ambiguously elsewhere)

        own = _call_candidate(
            source="result_payload",
            trace=trace,
            tool_name=attrs.get("tool_name"),
            tool_input=attrs.get("tool_input") or attrs.get("tool_parameters"),
            when=log.get("time_unix_nano"),
            prompt_id=attrs.get("prompt.id"),
            ref_type="otel_log",
            ref_id=log.get("id") or log.get("log_id"),
        )
        for candidates in (
            span_candidates.get((session, tool_use_id), []),
            api_candidates.get((session, tool_use_id), []),
            [own] if own is not None else [],
        ):
            if not candidates:
                continue
            chosen = _single_call_identity(candidates, trace, attrs.get("tool_name"))
            if chosen is not None:
                recovered.append(_recovered_decision(log, tool_use_id, chosen))
                attrs.setdefault("prompt.id", chosen["prompt_id"])
                if str(attrs.get("tool_name") or "").strip() in _UNNAMED_TOOLS:
                    attrs["tool_name"] = chosen["tool_name"]
                if not _parse_json_payload(
                    attrs.get("tool_input") or attrs.get("tool_parameters")
                ):
                    attrs["tool_input"] = json.dumps(
                        chosen["tool_input"], ensure_ascii=False, sort_keys=True
                    )
            break
    return recovered


def _single_call_identity(
    candidates: list[dict], trace: str, result_tool_name: Any
) -> dict | None:
    """The one identity *candidates* agree on in *trace*, else ``None``."""
    if any(trace and item["trace"] and item["trace"] != trace for item in candidates):
        return None
    identities = {
        (item["tool_name"], json.dumps(item["tool_input"], sort_keys=True, default=str))
        for item in candidates
    }
    if len(identities) != 1:
        return None
    chosen = min(candidates, key=lambda item: float(item["when"] or 0))
    named = str(result_tool_name or "").strip()
    if named not in _UNNAMED_TOOLS and named != chosen["tool_name"]:
        return None
    return chosen


def _recovered_decision(
    result_log: dict[str, Any], tool_use_id: str, chosen: dict
) -> dict[str, Any]:
    """An in-memory tool_decision record rebuilt from *chosen* evidence."""
    result_attrs = result_log.get("attributes_json") or {}
    prompt_id = chosen["prompt_id"] or result_attrs.get("prompt.id")
    attrs: dict[str, Any] = {
        "event.name": "tool_decision",
        "tool_use_id": tool_use_id,
        "tool_name": chosen["tool_name"],
        "tool_parameters": json.dumps(
            chosen["tool_input"], ensure_ascii=False, sort_keys=True
        ),
        "call_recovery_source": chosen["source"],
        "call_recovery_ref_type": chosen["ref_type"],
        "call_recovery_ref": chosen["ref_id"],
    }
    if prompt_id:
        attrs["prompt.id"] = str(prompt_id)
    return {
        "session_id": result_log.get("session_id"),
        "trace_id": result_log.get("trace_id"),
        "span_id": result_log.get("span_id"),
        "time_unix_nano": chosen["when"],
        "event_sequence": None,
        "id": f"recovered-decision:{chosen['source']}:{tool_use_id}",
        "attributes_json": attrs,
        "resource_attributes_json": {},
        "log_body_json": {},
    }


def _log_ref_id(log: Any) -> str:
    """Return the best identifier string for a log record."""
    raw = _get_attr(log, "id") or _get_attr(log, "log_id") or ""
    return str(raw)


_TOOL_ACTION_FIELDS = (
    "file_path",
    "path",
    "pattern",
    "command",
    "full_command",
    "old_string",
    "new_string",
    "description",
    "query",
    "url",
    "offset",
    "limit",
    "replace_all",
)


def _tool_action_detail(value: Any) -> str:
    """Return bounded, deterministic action evidence from a tool input."""
    payload = _parse_json_payload(value)
    if not payload:
        return ""

    selected: dict[str, Any] = {}
    for key in _TOOL_ACTION_FIELDS:
        if key not in payload:
            continue
        item = payload[key]
        if isinstance(item, str) and len(item) > 800:
            item = item[:800] + "..."
        selected[key] = item
    if not selected:
        selected = payload

    detail = json.dumps(selected, ensure_ascii=False, sort_keys=True, default=str)
    return detail if len(detail) <= 4000 else detail[:4000] + "..."


_WRITE_CONTENT_HASH_DOMAIN = "write-content-v1\x00"


_WRITE_CONTENT_KEYS = ("content", "CodeContent", "Content", "file_text")


def _write_content_hash(tool_name: str | None, payload_value: Any) -> str | None:
    """Domain-prefixed SHA-256 of a whole-file write's complete input body.

    ``content`` is only trusted on the ``Write`` tool name; client-specific
    whole-body fields (``CodeContent``, ``Content``, ``file_text``) are
    recognised on any call that carries them as a string.  The bounded
    ``action_detail`` is never a source, because it truncates long strings.
    Only the digest is kept, never the file body.
    """
    payload = _parse_json_payload(payload_value)
    if not isinstance(payload, dict):
        return None
    content = payload.get("content") if tool_name == "Write" else None
    for key in _WRITE_CONTENT_KEYS[1:]:
        if not isinstance(content, str):
            content = payload.get(key)
    if not isinstance(content, str):
        return None
    return hashlib.sha256(
        (_WRITE_CONTENT_HASH_DOMAIN + content).encode("utf-8")
    ).hexdigest()


def _attach_tool_action_evidence(
    nodes: dict[str, BehaviorNode], logs: list[Any], spans: list[Any]
) -> None:
    """Attach tool lifecycle evidence to its span-lineage execution node."""
    by_exact_key: dict[tuple[str, str], list[BehaviorNode]] = defaultdict(list)
    by_tool_use_id: dict[str, list[BehaviorNode]] = defaultdict(list)
    by_span_id: dict[str, list[BehaviorNode]] = defaultdict(list)
    for node in nodes.values():
        if node.kind != "tool_execution":
            continue
        for ref in node.source_refs:
            if ref.ref_type == "otel_span":
                by_span_id[ref.ref_id].append(node)
        trace_id = node.entity_keys.get("trace_id", "")
        tool_use_id = node.entity_keys.get("tool_use_id")
        if not tool_use_id:
            continue
        by_exact_key[(tool_use_id, trace_id)].append(node)
        by_tool_use_id[tool_use_id].append(node)

    parent_by_span_id = {
        str(_get_attr(span, "span_id")): str(_get_attr(span, "parent_span_id") or "")
        for span in spans
        if _get_attr(span, "span_id")
    }
    decision_matches: dict[str, list[BehaviorNode]] = {}

    def lineage_matches(log: Any) -> list[BehaviorNode]:
        span_id = str(_get_attr(log, "span_id") or "")
        visited: set[str] = set()
        while span_id and span_id not in visited:
            visited.add(span_id)
            matches = by_span_id.get(span_id, [])
            if len(matches) == 1:
                return matches
            span_id = parent_by_span_id.get(span_id, "")
        return []

    tool_logs = []
    for log in logs:
        attrs = _get_attr(log, "attributes_json") or {}
        if not isinstance(attrs, dict) or attrs.get("event.name") not in {
            "tool_decision",
            "tool_result",
        }:
            continue
        tool_logs.append((log, attrs))

    tool_logs.sort(key=lambda item: item[1].get("event.name") != "tool_decision")
    for log, attrs in tool_logs:
        tool_use_id = attrs.get("tool_use_id")
        if not tool_use_id:
            continue
        tool_use_id = str(tool_use_id)
        trace_id = str(_get_attr(log, "trace_id") or "")
        matches = by_exact_key.get((tool_use_id, trace_id), [])
        if not matches and len(by_tool_use_id.get(tool_use_id, [])) == 1:
            matches = by_tool_use_id[tool_use_id]
        if not matches:
            matches = decision_matches.get(tool_use_id, [])
        if not matches:
            matches = lineage_matches(log)
        payload = (
            attrs.get("tool_parameters")
            if attrs.get("event.name") == "tool_decision"
            else attrs.get("tool_input")
        )
        detail = _tool_action_detail(payload)
        tool_action = extract_tool_action(attrs)
        content_hash = _write_content_hash(tool_action.tool_name, payload)
        if attrs.get("event.name") == "tool_decision" and matches:
            decision_matches[tool_use_id] = matches
        for node in matches:
            node.entity_keys.setdefault("tool_use_id", tool_use_id)
            if detail:
                node.entity_keys["action_detail"] = detail
            if content_hash:
                node.entity_keys["write_content_hash"] = content_hash
            node.entity_keys["tool_name"] = tool_action.tool_name
            if tool_action.command:
                node.entity_keys["action_command"] = tool_action.command
            if tool_action.action_identity:
                node.entity_keys["action_identity"] = tool_action.action_identity
            if not tool_action.action_identity and tool_action.tool_input_hash:
                node.entity_keys["tool_input_hash"] = tool_action.tool_input_hash
            prompt_id = attrs.get("prompt.id")
            if prompt_id is not None:
                node.entity_keys.setdefault("prompt_id", str(prompt_id))
            ref_id = _log_ref_id(log)
            if ref_id and not any(
                ref.ref_type == "otel_log" and ref.ref_id == ref_id
                for ref in node.source_refs
            ):
                node.source_refs.append(
                    SourceRef(
                        ref_type="otel_log",
                        ref_id=ref_id,
                        role="supplementary",
                    )
                )


def _safe_int(d: dict | None, key: str) -> int | None:
    """Return ``int(d[key])``, or None when *d* is None, non-dict, or missing *key*."""
    if d is None:
        return None
    if not isinstance(d, dict):
        return None
    val = d.get(key)
    if val is None:
        return None
    try:
        return int(val)
    except (ValueError, TypeError):
        return None


def _extract_token_resource(attrs: dict) -> dict | None:
    """Extract token ``resource_usage`` from OTel span/log attributes.

    Claude Code ``claude_code.llm_request`` spans and ``api_request`` log
    events carry flat attributes: ``input_tokens``, ``output_tokens``,
    ``cache_read_tokens``, ``cache_creation_tokens``.
    Per the claude-code OTel monitoring conventions (``claude_code.llm_request``
    / ``api_request`` span and log names).
    """
    input_tokens = _safe_int(attrs, "input_tokens")
    output_tokens = _safe_int(attrs, "output_tokens")
    if input_tokens is None and output_tokens is None:
        return None
    cache_read = _safe_int(attrs, "cache_read_tokens") or 0
    cache_create = _safe_int(attrs, "cache_creation_tokens") or 0
    inp = input_tokens or 0
    out = output_tokens or 0
    # Approximate cost: $3/MTok input, $15/MTok output, $0.3/MTok cache_read
    cost = inp * 3.0 + out * 15.0 + cache_read * 0.3
    return {
        "token": {
            "input_tokens": inp,
            "output_tokens": out,
            "cache_read_tokens": cache_read,
            "cache_creation_tokens": cache_create,
            "cost_weighted": cost / 1_000_000,
        }
    }


def _extract_duration_resource(
    attrs: dict, when_start: float, when_end: float
) -> dict | None:
    """Extract a cost-relevant ``resource_usage`` dict for span kinds that
    carry timing/execution cost rather than LLM token counts.

    Applies to ``tool_execution`` (``claude_code.tool`` /
    ``claude_code.tool.execution``), ``permission_wait``
    (``claude_code.tool.blocked_on_user``), and ``hook``
    (``claude_code.hook``) span nodes.

    ``duration_ms`` is derived from *when_start*/*when_end* (nanosecond unix
    timestamps) whenever both are present and non-zero — this always yields a
    value for real spans, since every span has start/end times.  Additional
    fields are only added when present in *attrs*; nothing is fabricated.
    """
    result: dict[str, Any] = {}

    if when_start and when_end and when_end >= when_start:
        result["duration_ms"] = (when_end - when_start) / 1_000_000

    # Tool execution outcome/size signals (see metrics/tool_profile.py for
    # the equivalent per-session aggregation over the same span attributes).
    success = attrs.get("success")
    if success is not None:
        result["success"] = success

    error = attrs.get("error") or attrs.get("error_message")
    if error is not None:
        result["error"] = error

    # hook-specific cost signals
    num_blocking = attrs.get("num_blocking")
    if num_blocking is not None:
        result["num_blocking"] = num_blocking

    if not result:
        return None
    return {"execution": result}


def _status_from_success(success: Any) -> NodeStatus:
    """Map a ``tool_result`` ``success`` flag to a :data:`NodeStatus`.

    Real Claude Code telemetry encodes ``success`` as the string ``"true"`` /
    ``"false"``; booleans are handled for robustness. Anything else leaves the
    status ``"unknown"`` (never fabricated)."""
    if isinstance(success, bool):
        return "completed" if success else "failed"
    if isinstance(success, str):
        low = success.strip().lower()
        if low == "true":
            return "completed"
        if low == "false":
            return "failed"
    return "unknown"


def _status_from_status_code(status_code: Any) -> NodeStatus:
    """Map an OTel span ``status_code`` to a :data:`NodeStatus`.

    OTel status codes: 0=UNSET, 1=OK, 2=ERROR. Real records also carry the
    string forms (``"OK"``/``"ERROR"``, ``"STATUS_CODE_ERROR"``). Only an ERROR
    maps to ``failed`` and only an OK to ``completed``; UNSET/unknown stays
    ``"unknown"`` (never fabricated)."""
    if status_code is None:
        return "unknown"
    text = str(status_code).strip().lower()
    if text in ("2", "error", "status_code_error"):
        return "failed"
    if text in ("1", "ok", "status_code_ok"):
        return "completed"
    return "unknown"


def _build_what(kind: str, raw_name: str, tool_name: str | None) -> str:
    """Build a human-readable ``what`` string for a :class:`BehaviorNode`.

    When *tool_name* is known (e.g. ``"Grep"``, ``"Bash"``), the result is
    ``"Grep: tool_execution"``.  When *tool_name* is ``None``, falls back
    to *raw_name* (the OTel ``event.name`` or ``span_name``).
    """
    if tool_name:
        return f"{tool_name}: {kind}"
    return raw_name


def _nanos(source: Any, attr: str) -> float:
    """Return a float Unix-nano timestamp, or 0.0 if unavailable."""
    val = _get_attr(source, attr)
    if val is None:
        return 0.0
    try:
        return float(val)
    except (ValueError, TypeError):
        return 0.0


# ---------------------------------------------------------------------------
# Node builders (per-record)
# ---------------------------------------------------------------------------


def _build_log_node(log: Any) -> BehaviorNode | None:
    """Build a ``log_only`` :class:`BehaviorNode` from one OTel log record.

    Returns ``None`` when the record has an unknown or missing ``event.name``,
    or when the key field needed for a stable *node_id* is absent.
    """
    fields = extract_log_fields(log)

    event_name = fields.event_name
    if event_name is None:
        return None

    mapping = _LOG_EVENT_MAP.get(event_name)
    if mapping is None:
        return None  # unknown event.name → skip

    kind, id_prefix, id_key = mapping
    id_value = getattr(fields, id_key)
    # event_sequence is nullable in OTel — fall back to the log record's
    # own id so lifecycle/error/feedback nodes aren't silently dropped.
    if id_value is None or id_value == "":
        if id_key == "event_sequence":
            fallback = _get_attr(log, "id") or _get_attr(log, "log_id")
            if fallback:
                id_value = str(fallback)
            else:
                return None
        else:
            return None

    node_id = f"{id_prefix}:{id_value}"

    # ---- entity_keys ----
    entity_keys: dict[str, str] = {}
    span_id = _get_attr(log, "span_id")
    if span_id is not None:
        entity_keys["span_id"] = str(span_id)
    if fields.tool_use_id is not None:
        entity_keys["tool_use_id"] = str(fields.tool_use_id)
    if fields.request_id is not None:
        entity_keys["request_id"] = str(fields.request_id)
    if fields.prompt_id is not None:
        entity_keys["prompt_id"] = str(fields.prompt_id)
    trace_id = _get_attr(log, "trace_id")
    if trace_id is not None:
        entity_keys["trace_id"] = str(trace_id)

    log_attrs = _get_attr(log, "attributes_json") or {}
    if not isinstance(log_attrs, dict):
        log_attrs = {}
    action_payload = (
        log_attrs.get("tool_parameters")
        if kind == "tool_decision"
        else log_attrs.get("tool_input")
    )
    if kind in {"tool_decision", "tool_result"}:
        action_detail = _tool_action_detail(action_payload)
        tool_action = extract_tool_action(log_attrs)
        if action_detail:
            entity_keys["action_detail"] = action_detail
        content_hash = _write_content_hash(tool_action.tool_name, action_payload)
        if content_hash:
            entity_keys["write_content_hash"] = content_hash
        entity_keys["tool_name"] = tool_action.tool_name
        if tool_action.command:
            entity_keys["action_command"] = tool_action.command
        if tool_action.action_identity:
            entity_keys["action_identity"] = tool_action.action_identity
        if not tool_action.action_identity and tool_action.tool_input_hash:
            entity_keys["tool_input_hash"] = tool_action.tool_input_hash
        if kind == "tool_result":
            result_hash = _tool_result_hash(_get_attr(log, "log_body_json"))
            if result_hash:
                entity_keys["result_hash"] = result_hash
                _set_result_excerpt(entity_keys, _get_attr(log, "log_body_json"))

    # ---- status (tool_result success -> failed/completed) ----
    status: NodeStatus = "unknown"
    if kind == "tool_result":
        status = _status_from_success(log_attrs.get("success"))

    # ---- timestamps ----
    # OTel logs typically carry time_unix_nano or timestamp; fall back to 0.
    ts = _get_attr(log, "time_unix_nano") or _get_attr(log, "timestamp")
    when = _nanos({"ts": ts}, "ts")

    # ---- source reference ----
    source_ref = SourceRef(
        ref_type="otel_log",
        ref_id=_log_ref_id(log),
        role="primary",
    )
    source_refs = [source_ref]
    recovery_source = log_attrs.get("call_recovery_source")
    if kind == "tool_decision" and recovery_source:
        # A decision rebuilt from other evidence names that evidence, so the
        # node never reads as a logged call.
        source_refs.append(
            SourceRef(
                ref_type=str(log_attrs.get("call_recovery_ref_type") or "derived"),
                ref_id=str(log_attrs.get("call_recovery_ref") or ""),
                role="supplementary",
                join_strategy=f"call_recovery:{recovery_source}",
            )
        )

    session_id = str(_get_attr(log, "session_id", "") or "")

    # P1-2: extract token resource for llm_decision log nodes
    resource_usage: dict | None = None
    if kind == "llm_decision":
        resource_usage = _extract_token_resource(log_attrs)

    # A user_prompt is the only prompt-side record that carries the user's
    # actual request. Preserve it verbatim so intent construction does not
    # mistake the OTel event name for the user's intent.
    prompt_text = log_attrs.get("prompt") if isinstance(log_attrs, dict) else None
    if not isinstance(prompt_text, str) or not prompt_text.strip():
        log_body = _json_dict(_get_attr(log, "log_body_json"))
        prompt_text = log_body.get("text")
    if kind == "prompt" and isinstance(prompt_text, str) and prompt_text.strip():
        what = prompt_text
        entity_keys["intent_source"] = "user_prompt"
    else:
        # P2: build what with real tool name when available
        what = _build_what(kind, event_name, fields.tool_name)

    return BehaviorNode(
        node_id=node_id,
        kind=kind,
        node_mode="log_only",
        what=what,
        entity_keys=entity_keys,
        source_refs=source_refs,
        when_start=when,
        when_end=when,
        session_id=session_id,
        resource_usage=resource_usage,
        status=status,
    )


def _build_span_node(span: Any) -> BehaviorNode | None:
    """Build a ``span_only`` :class:`BehaviorNode` from one OTel span.

    Returns ``None`` when *span_name* is unknown or *span_id* is missing.
    """
    span_name = _get_attr(span, "span_name")
    if span_name is None:
        return None

    mapping = _SPAN_NAME_MAP.get(span_name)
    if mapping is None:
        return None  # unknown span_name → skip

    kind, id_prefix = mapping
    span_id = _get_attr(span, "span_id")
    if not span_id:  # None or empty string → skip
        return None

    node_id = f"{id_prefix}:{span_id}"

    # ---- entity keys from span attributes ----
    attrs = _get_attr(span, "attributes_json") or {}
    if not isinstance(attrs, dict):
        attrs = {}

    entity_keys: dict[str, str] = {"span_id": str(span_id)}

    trace_id = _get_attr(span, "trace_id")
    if trace_id is not None:
        entity_keys["trace_id"] = str(trace_id)

    tool_use_id = attrs.get("tool_use_id")
    if tool_use_id is not None:
        entity_keys["tool_use_id"] = str(tool_use_id)

    request_id = attrs.get("request_id")
    if request_id is not None:
        entity_keys["request_id"] = str(request_id)

    prompt_id = attrs.get("prompt.id")
    if prompt_id is not None:
        entity_keys["prompt_id"] = str(prompt_id)

    # Thread file_path onto tool nodes so the redundancy detector can derive
    # input signatures directly from node metadata (without needing a dataflow edge).
    # This is additive — does not change node_id or merge logic.
    if kind == "tool_execution":
        file_path = attrs.get("file_path")
        if file_path is not None:
            entity_keys["file_path"] = str(file_path)
        tool_action = extract_tool_action(attrs)
        entity_keys["tool_name"] = tool_action.tool_name
        if tool_action.command:
            entity_keys["action_command"] = tool_action.command
        if tool_action.action_identity:
            entity_keys["action_identity"] = tool_action.action_identity
        if not tool_action.action_identity and tool_action.tool_input_hash:
            entity_keys["tool_input_hash"] = tool_action.tool_input_hash

    # ---- timestamps ----
    when_start = _nanos(span, "start_time_unix_nano")
    when_end = _nanos(span, "end_time_unix_nano")

    source_ref = SourceRef(
        ref_type="otel_span",
        ref_id=str(span_id),
        role="primary",
    )

    # P1-2: extract token resource for llm_decision span nodes
    resource_usage: dict | None = None
    if kind == "llm_decision":
        resource_usage = _extract_token_resource(attrs)
    elif kind in ("tool_execution", "permission_wait", "hook"):
        resource_usage = _extract_duration_resource(attrs, when_start, when_end)

    # P2: build what with real tool name when available
    tool_name = attrs.get("tool_name")
    what = _build_what(kind, span_name, tool_name)

    # ---- status (OTel span status_code -> failed/completed) ----
    status = _status_from_status_code(_get_attr(span, "status_code"))

    return BehaviorNode(
        node_id=node_id,
        kind=kind,
        node_mode="span_only",
        what=what,
        entity_keys=entity_keys,
        source_refs=[source_ref],
        when_start=when_start,
        when_end=when_end,
        primary_span_id=str(span_id),
        trace_ids=[str(trace_id)] if trace_id is not None else [],
        session_id=str(_get_attr(span, "session_id", "") or ""),
        resource_usage=resource_usage,
        status=status,
    )


# ---------------------------------------------------------------------------
# Merge
# ---------------------------------------------------------------------------


def _merge_span_nodes(
    outer_node: BehaviorNode, inner_node: BehaviorNode
) -> BehaviorNode:
    """Merge two span_only nodes (outer canonical, inner absorbed as supplementary).

    Used by :func:`_collapse_tool_execution` to fold a ``claude_code.tool.execution``
    inner span into the canonical ``claude_code.tool`` outer span node.

    Rules:
    - *outer_node*'s ``node_id`` is preserved as canonical.
    - Inner node's source refs are appended as ``role="supplementary"``.
    - Timestamps: envelope (min start, max end).
    - ``entity_keys``: union; outer keys win on conflict.
    - ``resource_usage``: first non-None wins (outer preferred).
    """
    combined_refs: list[SourceRef] = list(outer_node.source_refs)
    for ref in inner_node.source_refs:
        combined_refs.append(
            SourceRef(
                ref_type=ref.ref_type,
                ref_id=ref.ref_id,
                role="supplementary",
                join_strategy=ref.join_strategy,
                confidence=ref.confidence,
            )
        )

    # entity_keys: union, outer wins on conflict
    merged_keys = dict(inner_node.entity_keys)
    merged_keys.update(outer_node.entity_keys)

    when_start = min(outer_node.when_start, inner_node.when_start)
    when_end = max(outer_node.when_end, inner_node.when_end)

    trace_ids = sorted(set(outer_node.trace_ids + inner_node.trace_ids))

    resource_usage = outer_node.resource_usage or inner_node.resource_usage

    return BehaviorNode(
        node_id=outer_node.node_id,
        kind=outer_node.kind,
        node_mode=outer_node.node_mode,
        what=outer_node.what,
        entity_keys=merged_keys,
        source_refs=combined_refs,
        when_start=when_start,
        when_end=when_end,
        primary_span_id=outer_node.primary_span_id or inner_node.primary_span_id,
        trace_ids=trace_ids,
        session_id=outer_node.session_id or inner_node.session_id,
        resource_usage=resource_usage,
        status=outer_node.status,
        confidence=min(outer_node.confidence, inner_node.confidence),
    )


def _collapse_tool_execution(
    nodes: dict[str, BehaviorNode],
    spans: list[Any],
) -> None:
    """Collapse duplicate ``tool_execution`` node pairs into one canonical node.

    A pair consists of:
    - An *outer* span (``claude_code.tool``) → node_id ``tool_execution:<outer_span_id>``
    - An *inner* span (``claude_code.tool.execution``) whose ``parent_span_id``
      points to the outer span AND which shares the same ``tool_use_id``
      → node_id ``tool_execution:<inner_span_id>``

    When such a pair is found, the inner node is absorbed into the outer node
    (outer node_id is kept as canonical).  The inner node is removed from *nodes*
    in-place.

    Edge case: if only one of the pair exists, or ``tool_use_id`` differs, leave
    as-is.

    Args:
        nodes: The node dict produced by Phase 1+2 of :func:`build_nodes`
               (mutated in place).
        spans: The same raw span list passed to :func:`build_nodes`, used to
               identify ``claude_code.tool.execution`` spans and their parents.
    """
    # Build a lookup: (span_id, trace_id) → span (for all spans that produced
    # a node).  Trace-scoped for the same reason as build_edges's
    # span_id_to_node: a raw OTel span_id is only guaranteed unique WITHIN one
    # trace, and two different traces can legitimately reuse the same span_id
    # (e.g. two sub-agents replaying/sharing instrumentation).  An earlier
    # version of this function keyed span_by_id by bare span_id only, which
    # meant a same-span_id pair from two different traces silently collided:
    # whichever span was inserted last would answer EVERY parent-span lookup
    # for that span_id, causing an inner .tool.execution span from trace A to
    # be merged into trace B's outer node (fabricated cross-trace evidence in
    # source_refs — an N3/N4 violation, caught via scenario S's mock data).
    span_by_id: dict[tuple[str, str], Any] = {}
    for span in spans:
        sid = _get_attr(span, "span_id")
        if sid:
            span_by_id[(sid, str(_get_attr(span, "trace_id") or ""))] = span

    # Lookup: (primary_span_id, trace_id) → node.  Built directly from the
    # already-materialized `nodes` dict rather than re-deriving node_ids from
    # span_id strings, so it works regardless of whether Phase 2 gave a node
    # the plain node_id or the "@<trace_id>"-disambiguated one.
    node_by_span_and_trace: dict[tuple[str, str], BehaviorNode] = {}
    for node in nodes.values():
        if node.primary_span_id:
            t_id = node.entity_keys.get("trace_id", "")
            node_by_span_and_trace[(node.primary_span_id, t_id)] = node

    # Iterate over inner (.execution) spans and match to outer (.tool) spans
    for span in spans:
        if _get_attr(span, "span_name") != "claude_code.tool.execution":
            continue

        inner_span_id = _get_attr(span, "span_id")
        if not inner_span_id:
            continue
        span_trace_id = str(_get_attr(span, "trace_id") or "")
        inner_node = node_by_span_and_trace.get((inner_span_id, span_trace_id))
        if inner_node is None:
            continue

        parent_span_id = _get_attr(span, "parent_span_id")
        if not parent_span_id:
            continue

        # The parent must be a claude_code.tool span in the SAME trace (an
        # OTel parent/child pair always shares one trace tree).
        parent_span = span_by_id.get((parent_span_id, span_trace_id))
        if parent_span is None:
            continue
        if _get_attr(parent_span, "span_name") != "claude_code.tool":
            continue

        outer_node = node_by_span_and_trace.get((parent_span_id, span_trace_id))
        if outer_node is None:
            continue

        # Both nodes must be tool_execution kind (they always are, but guard anyway)
        if inner_node.kind != "tool_execution" or outer_node.kind != "tool_execution":
            continue

        # Verify same tool_use_id (guard against mis-parented spans)
        inner_tuid = inner_node.entity_keys.get("tool_use_id")
        outer_tuid = outer_node.entity_keys.get("tool_use_id")
        if inner_tuid is not None and outer_tuid is not None and inner_tuid != outer_tuid:
            continue  # different tool_use_ids — don't merge

        # Merge: absorb inner into outer.  Use the node's OWN node_id (which
        # may be plain or "@<trace_id>"-disambiguated) rather than
        # reconstructing it from the bare span_id, so disambiguated nodes are
        # written back under the correct key.
        merged = _merge_span_nodes(outer_node, inner_node)
        nodes[outer_node.node_id] = merged
        if inner_node.node_id != outer_node.node_id:
            del nodes[inner_node.node_id]


def _merge_nodes(log_node: BehaviorNode, span_node: BehaviorNode) -> BehaviorNode:
    """Merge a log_only node and a span_only node into one normalized node.

    The log node's *node_id* is preserved (log is the "primary" axis per T5).
    Source refs are concatenated: log first (role=primary), span second
    (role=supplementary).
    """
    # ---- source_refs: log first, span supplementary ----
    # Preserve existing roles (important when log_node is already normalized).
    combined_refs: list[SourceRef] = []
    for ref in log_node.source_refs:
        combined_refs.append(
            SourceRef(
                ref_type=ref.ref_type,
                ref_id=ref.ref_id,
                role=ref.role,
                join_strategy=ref.join_strategy,
                confidence=ref.confidence,
            )
        )
    for ref in span_node.source_refs:
        combined_refs.append(
            SourceRef(
                ref_type=ref.ref_type,
                ref_id=ref.ref_id,
                role="supplementary",
                join_strategy=ref.join_strategy,
                confidence=ref.confidence,
            )
        )

    # ---- entity_keys: union, log keys win on conflict ----
    merged_keys = dict(span_node.entity_keys)  # span first
    merged_keys.update(log_node.entity_keys)   # log overwrites

    # ---- timestamps: envelope ----
    when_start = min(log_node.when_start, span_node.when_start)
    when_end = max(log_node.when_end, span_node.when_end)

    # ---- trace_ids: union ----
    trace_ids = sorted(set(log_node.trace_ids + span_node.trace_ids))

    # ---- status: prefer non-unknown ----
    status = log_node.status
    if status == "unknown":
        status = span_node.status

    # P1 fix: preserve resource_usage from span (or log as fallback) so
    # normalized nodes carry token resource data for history-state pressure
    # scoring.  Without this, _merge_nodes silently drops the only resource
    # data available, and NodePressureProvider → select_high_pressure_nodes
    # returns zero candidates → KB never accumulates.
    resource_usage = span_node.resource_usage or log_node.resource_usage

    if log_node.kind == "prompt" and log_node.entity_keys.get("intent_source") == "user_prompt":
        what = log_node.what
    else:
        what = f"{log_node.what} + {span_node.what}"

    return BehaviorNode(
        node_id=log_node.node_id,
        kind=log_node.kind,
        node_mode="normalized",
        what=what,
        entity_keys=merged_keys,
        source_refs=combined_refs,
        when_start=when_start,
        when_end=when_end,
        primary_span_id=span_node.primary_span_id or log_node.primary_span_id,
        trace_ids=trace_ids,
        session_id=log_node.session_id or span_node.session_id,
        resource_usage=resource_usage,
        status=status,
        confidence=min(log_node.confidence, span_node.confidence),
    )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def build_nodes(
    spans: list[Any],
    logs: list[Any],
) -> dict[str, BehaviorNode]:
    r"""Build a dict of *node_id* → :class:`BehaviorNode`.

    Phases:
        1. Traverse *logs*, create ``log_only`` nodes (T5).
        2. Traverse *spans*, create ``span_only`` nodes (T6).
        3. For each span node, check strong-key overlap with an existing
           log node (tool_use_id / request_id / prompt_id).  When both
           nodes belong to the same merge group they are collapsed into a
           single ``normalized`` node.

    Parameters:
        spans: OTel span records (ORM objects or plain dicts).
        logs: OTel log records (ORM objects or plain dicts).

    Returns:
        A dictionary keyed by *node_id*.
    """
    nodes: dict[str, BehaviorNode] = {}

    # Index for quick strong-key lookup during merge.
    # (key_name, value) → [log nodes sharing this key]
    # Must be a list because multiple log nodes can share the same key
    # (e.g. tool_decision + tool_result for the same tool_use_id).
    log_index: dict[tuple[str, str], list[BehaviorNode]] = {}

    # Real-machine ``tool_result`` logs carry an empty body; their payload
    # lives in the tool span's ``tool.output`` event.  Without this fallback
    # those results get no ``result_hash`` and ``_detect_zero_info_repeat``
    # can never fire on machine data (a mapping gap, not a logic gap).
    tool_output_bodies = _span_tool_output_index(spans)

    # ---- Phase 1: logs → log_only nodes ----
    for log in logs:
        node = _build_log_node(log)
        if node is None:
            continue

        if node.kind == "tool_result" and "result_hash" not in node.entity_keys:
            log_attrs = _get_attr(log, "attributes_json")
            tool_use_id = (
                str(log_attrs.get("tool_use_id") or "")
                if isinstance(log_attrs, dict)
                else ""
            )
            body = tool_output_bodies.get(tool_use_id)
            fallback_hash = _tool_output_result_hash(body)
            if fallback_hash:
                node.entity_keys["result_hash"] = fallback_hash
                # The excerpt follows the hash's source, never a mix of both.
                _set_result_excerpt(node.entity_keys, body)

        # Fix J: trace-aware deduplication.
        #
        # The base node_id is derived from the strongest available key
        # (tool_use_id, request_id, prompt_id, or event_sequence).  In a
        # single-trace session this is unique — keep current behaviour.
        #
        # When two *different* traces share the same key value (e.g. two
        # parallel sub-agents reusing the same tool_use_id), the second log
        # record would be silently dropped by the plain `in nodes` guard,
        # violating N3.  Instead, when a collision is detected AND the
        # colliding node came from a *different* trace_id, we disambiguate
        # by appending `@<trace_id>` to the node_id.  Both nodes then
        # survive independently.
        #
        # Rules:
        # • Same node_id, no existing entry          → store as-is (common case)
        # • Same node_id, existing entry, same trace → true duplicate → skip (current behaviour)
        # • Same node_id, existing entry, diff trace → suffix node_id with @<trace_id>
        # • trace_id absent on either side          → fall back to skip (current behaviour,
        #   avoids false disambiguation under incomplete telemetry)
        if node.node_id in nodes:
            existing = nodes[node.node_id]
            log_trace_id = str(_get_attr(log, "trace_id") or "")
            existing_trace_id = existing.entity_keys.get("trace_id", "")
            if log_trace_id and existing_trace_id and log_trace_id != existing_trace_id:
                # Different trace — disambiguate to prevent silent drop.
                disambig_id = f"{node.node_id}@{log_trace_id}"
                if disambig_id not in nodes:
                    node = BehaviorNode(
                        node_id=disambig_id,
                        kind=node.kind,
                        node_mode=node.node_mode,
                        what=node.what,
                        entity_keys=dict(node.entity_keys),
                        source_refs=list(node.source_refs),
                        when_start=node.when_start,
                        when_end=node.when_end,
                        primary_span_id=node.primary_span_id,
                        trace_ids=list(node.trace_ids),
                        resource_usage=node.resource_usage,
                        status=node.status,
                        confidence=node.confidence,
                        session_id=node.session_id,
                    )
                    # Record trace_id in entity_keys so edge indexes can use it.
                    node.entity_keys["trace_id"] = log_trace_id
                    nodes[disambig_id] = node
                    # Index the disambiguated node under its entity keys.
                    for key_name in _MERGE_KEY_NAMES:
                        val = node.entity_keys.get(key_name)
                        if val is not None:
                            log_index.setdefault((key_name, val), []).append(node)
                # Whether we stored the disambiguated node or found it already, skip
                # the normal insert path below.
            # else: true duplicate (same trace or no trace_id) → skip as before
            continue

        # Fix J: store trace_id from the log record into entity_keys so that
        # the edge indexes (keyed by (tool_use_id, trace_id)) can correctly
        # group this log node with its corresponding span node.
        # _build_log_node does not extract trace_id; we add it here.
        log_trace_id = str(_get_attr(log, "trace_id") or "")
        if log_trace_id:
            node.entity_keys["trace_id"] = log_trace_id

        nodes[node.node_id] = node

        for key_name in _MERGE_KEY_NAMES:
            val = node.entity_keys.get(key_name)
            if val is not None:
                log_index.setdefault((key_name, val), []).append(node)

    # ---- Phase 2: spans → span_only (or merge) ----
    for span in spans:
        node = _build_span_node(span)
        if node is None:
            continue

        span_trace_id = node.entity_keys.get("trace_id", "")

        # Try to merge with an existing log node via strong keys.
        #
        # Trace-scoping: only consider log candidates that either share the
        # same trace_id as this span, or have no trace_id recorded (missing
        # telemetry — fall back to the pre-existing untraced behaviour so we
        # don't silently refuse a merge under incomplete data). This prevents
        # merging a span node with a log node from a DIFFERENT trace when
        # tool_use_ids (or other strong keys) happen to collide across
        # parallel sub-agent traces.
        merged = False
        for key_name in _MERGE_KEY_NAMES:
            val = node.entity_keys.get(key_name)
            if val is None:
                continue

            candidates = log_index.get((key_name, val), [])
            if not candidates:
                continue

            merge_group = _MERGE_GROUPS.get(key_name, set())

            # Find the first candidate whose kind is in the same merge group
            # AND whose trace_id is compatible with this span's trace_id.
            chosen: BehaviorNode | None = None
            chosen_idx: int = -1
            for i, c in enumerate(candidates):
                if c.kind not in merge_group or node.kind not in merge_group:
                    continue
                cand_trace_id = c.entity_keys.get("trace_id", "")
                if span_trace_id and cand_trace_id and span_trace_id != cand_trace_id:
                    # Different, known traces — not the same logical event;
                    # skip this candidate to avoid a cross-trace false merge.
                    continue
                chosen = c
                chosen_idx = i
                break

            if chosen is None:
                continue

            # Merge: chosen log_node is consumed and replaced.
            merged_node = _merge_nodes(chosen, node)
            del nodes[chosen.node_id]
            nodes[merged_node.node_id] = merged_node

            # Remove the consumed log node from the index and replace
            # with the merged node so subsequent spans with the same key
            # merge into the already-normalized node.
            del candidates[chosen_idx]
            if not candidates:
                del log_index[(key_name, val)]
            for kn in _MERGE_KEY_NAMES:
                v = merged_node.entity_keys.get(kn)
                if v is not None:
                    log_index.setdefault((kn, v), []).append(merged_node)

            merged = True
            break

        if not merged:
            # Fix J (extended to Phase 2 / span nodes): trace-aware
            # disambiguation, mirroring the Phase 1 log-node rule exactly.
            #
            # • Same node_id, no existing entry           → store as-is (common case)
            # • Same node_id, existing entry, same trace   → true duplicate → skip
            # • Same node_id, existing entry, diff trace   → suffix node_id with @<trace_id>
            # • trace_id absent on either side             → fall back to skip (current
            #   behaviour, avoids false disambiguation under incomplete telemetry)
            if node.node_id not in nodes:
                nodes[node.node_id] = node
            else:
                existing = nodes[node.node_id]
                existing_trace_id = existing.entity_keys.get("trace_id", "")
                if span_trace_id and existing_trace_id and span_trace_id != existing_trace_id:
                    disambig_id = f"{node.node_id}@{span_trace_id}"
                    if disambig_id not in nodes:
                        node = BehaviorNode(
                            node_id=disambig_id,
                            kind=node.kind,
                            node_mode=node.node_mode,
                            what=node.what,
                            entity_keys=dict(node.entity_keys),
                            source_refs=list(node.source_refs),
                            when_start=node.when_start,
                            when_end=node.when_end,
                            primary_span_id=node.primary_span_id,
                            trace_ids=list(node.trace_ids),
                            resource_usage=node.resource_usage,
                            status=node.status,
                            confidence=node.confidence,
                            session_id=node.session_id,
                        )
                        nodes[disambig_id] = node
                # else: true duplicate (same trace or no trace_id) → skip as before

    # ---- Phase 3: collapse duplicate tool_execution node pairs ----
    # Each tool call produces TWO span nodes (claude_code.tool + .tool.execution).
    # Fold the inner (.execution) into the outer (.tool) so each tool call has
    # exactly ONE tool_execution node (spec §2.2 N1/N2).
    _collapse_tool_execution(nodes, spans)

    return nodes


# ---------------------------------------------------------------------------
# Edge building (T7 / T8 / T9)
# ---------------------------------------------------------------------------


def _build_event_sequence_index(logs: list[Any]) -> dict[str, int]:
    """Map *node_id* → *event_sequence* for log-produced nodes.

    Uses the same event-name→node-id logic as ``_build_log_node`` so the
    resulting ``node_id`` keys match those returned by :func:`build_nodes`.
    """
    index: dict[str, int] = {}
    for log in logs:
        fields = extract_log_fields(log)
        seq = fields.event_sequence
        if seq is None:
            continue
        event_name = fields.event_name
        if event_name is None:
            continue
        mapping = _LOG_EVENT_MAP.get(event_name)
        if mapping is None:
            continue
        _kind, id_prefix, id_key = mapping
        id_value = getattr(fields, id_key)
        if id_value is None or id_value == "":
            continue
        node_id = f"{id_prefix}:{id_value}"
        index[node_id] = seq
    return index


def _make_tool_chain_edge(
    src: BehaviorNode,
    tgt: BehaviorNode,
    tool_use_id: str,
    chain_desc: str,
    rule_id: str,
) -> CausalEdge:
    """Create a deterministic *trigger* edge for a ``tool_use_id`` chain.

    *rule_id* distinguishes which link of the chain produced this edge:
    ``"C2"`` for tool_decision→tool_execution, ``"C3"`` for
    tool_execution→tool_result, and ``"C2"`` again for the degraded
    decision→result fallback (it plays the same role as C2 when the
    execution node is missing).
    """
    return CausalEdge(
        edge_id=f"trigger:{src.node_id}->{tgt.node_id}",
        source_node_id=src.node_id,
        target_node_id=tgt.node_id,
        edge_type="trigger",
        source_confidence="deterministic",
        confidence=1.0,
        direction_reason=f"tool_use_id deterministic chain: {chain_desc}",
        evidence_keys=[f"tool_use_id:{tool_use_id}"],
        session_id=src.session_id or tgt.session_id,
        rule_id=rule_id,
    )


def _retry_identity_from_attrs(attrs: dict) -> tuple[str | None, str | None]:
    """从一条 tool_decision / tool_result 日志的 attrs 里取出可用于配对的真实身份：

    返回 ``(action_identity, target)``：
      * ``action_identity`` —— 对 Bash 这类有命令文本的工具非空（命令一致才等价）；
        无命令的工具为 ``None``。
      * ``target`` —— 操作对象签名：文件类（Read/Edit/Write/NotebookEdit）取
        ``file_path``/``notebook_path``；检索类（Grep/Glob）取 ``path`` 与 ``pattern``
        的组合（只有同 path 同 pattern 才算同一次检索，避免不同 pattern 被当成同一次而误连
        loop 边）；其余（Task/TaskOutput/MCP）为 ``None``。

    两者都为 ``None`` 就是【身份坍缩】工具，配不出真实身份、不建反馈边。
    ``tool_input``/``tool_parameters`` 既可能是 JSON 串也可能是已解析的 dict，统一用
    ``_parse_json_payload`` 兼容。
    """
    action_identity = extract_tool_action(attrs).action_identity
    payload = _parse_json_payload(attrs.get("tool_input"))
    if not payload:
        payload = _parse_json_payload(attrs.get("tool_parameters"))

    file_like = (
        attrs.get("file_path")
        or payload.get("file_path")
        or payload.get("notebook_path")
    )
    if file_like:
        target: str | None = str(file_like)
    else:
        path = payload.get("path")
        pattern = payload.get("pattern")
        if path or pattern:
            target = f"{path or ''}\x00{pattern or ''}"
        else:
            target = None

    return (
        str(action_identity) if action_identity else None,
        target,
    )


def _feedback_identity_matches(
    fail_identity: tuple[str | None, str | None],
    retry_identity: tuple[str | None, str | None],
) -> bool:
    """失败节点与候选重试节点是否真实同身份：Bash 同 ``action_identity``，或文件类
    同 ``file_path``。两侧都拿不到身份（Task/TaskOutput/MCP）一律不算匹配。"""
    fail_action_identity, fail_file_path = fail_identity
    retry_action_identity, retry_file_path = retry_identity
    if (
        fail_action_identity
        and retry_action_identity
        and fail_action_identity == retry_action_identity
    ):
        return True
    if fail_file_path and retry_file_path and fail_file_path == retry_file_path:
        return True
    return False


def build_edges(
    nodes: dict[str, BehaviorNode],
    spans: list[Any],
    logs: list[Any],
) -> list[CausalEdge]:
    """Build deterministic skeleton edges on top of :func:`build_nodes` output.

    Returns a flat list of :class:`CausalEdge` objects (no ``CausalGraph`` wrapping).

    Steps (in order):

    1. **parent_span_id → contains** (T7):
       For every span whose *parent_span_id* points to another span that
       produced a node, emit a ``contains`` edge with deterministic confidence.
       ``parent_span_id`` MUST ONLY produce ``contains`` — never ``trigger``.

    2. **tool_use_id trigger chain** (T8):
       For each unique *tool_use_id*, chain ``tool_decision → tool_execution →
       tool_result`` with deterministic ``trigger`` edges.  Missing intermediate
       nodes are tolerated (edges degrade gracefully).

    3. **api_response_body → llm_decision → tool_decision** (T9):
       For ``api_request`` logs whose body contains ``type="tool_use"`` blocks,
       emit a deterministic ``trigger`` edge from the corresponding
       ``llm_decision`` to each ``tool_decision``.

    4. **turn-structure edges** (T9):
       Within the same *prompt_id*, emit heuristic ``trigger`` edges from
       ``tool_result`` to the next ``llm_decision`` (ordered by
       ``event.sequence``).  Time adjacency is *never* used to batch-connect
       unrelated nodes.

    5. **dataflow edges** (改动 3, extended with D4/D5/D6):
       Metadata-only produces ∩ consumes algorithm — no LLM.

       D1 (tier ① reference id, tool_use_id): deterministic confidence.
          ``tool_result`` carrying a ``tool_use_id`` whose id is referenced
          in a subsequent ``llm_decision``'s ``api_request_body.messages``
          (tool_result blocks) → dataflow A→B.

       D4 (llm_decision → tool_execution, tool_use block): deterministic
          confidence.  The same ``api_response_body`` tool_use block parsed
          by C1 also proves that the LLM's output ``input`` IS the tool
          call's arguments, i.e. data flows llm_decision → tool_execution.

       D5 (value-trace, tool_result → tool_execution): deterministic
          confidence.  If a string parameter value (≥8 chars) passed into a
          tool_execution's call arguments appears verbatim in the output of
          an earlier tool_result, that tool_result's content is the proven
          source of the value.  When D5 fires for a (source, target) pair,
          D2's path-match edge for that same pair is suppressed (rule-level
          supersession — a real content join beats a path-only heuristic).

       D2 (tier ② resource path, file_path, read precedes write): heuristic
          confidence, ambiguity_reason="path_match_not_content".  A
          read-type tool (Read/Grep/Glob) with ``file_path`` P → a later
          write/exec-type tool (Edit/Write/Bash) with the same P, ordered by
          event.sequence.

       D6 (tier ② resource path, file_path, write precedes read): heuristic
          confidence, ambiguity_reason="path_match_not_content".  Mirror of
          D2 in the opposite temporal direction — a write-type tool's
          tool_execution → a later read-type tool's tool_execution sharing
          the same file_path, modeling the filesystem as the data channel.

    6. **feedback edges** (改动 4):
       ``tool_result`` with ``success="false"`` followed by a later
       ``tool_decision`` for the same ``tool_name`` → heuristic feedback edge.
    """
    # Use dict for automatic edge-id deduplication.
    _edges: dict[str, CausalEdge] = {}

    def _add(edge: CausalEdge) -> None:
        if edge.edge_id not in _edges:
            _edges[edge.edge_id] = edge

    # ------------------------------------------------------------------
    # Indexes
    # ------------------------------------------------------------------

    # span_id → raw span record (for reading attrs of spans that did NOT
    # necessarily produce their own node, e.g. looking up a parent
    # `claude_code.tool` span's tool_use_id from a child permission_wait span).
    span_by_id_raw: dict[str, Any] = {}
    for span in spans:
        sid = _get_attr(span, "span_id")
        if sid:
            span_by_id_raw[sid] = span

    # span_id → node (via primary_span_id), trace-scoped like tool_use_id_to_nodes
    # (Fix J convention).  A raw OTel span_id is unique within one trace but
    # nothing prevents two different traces from producing colliding span_id
    # values (seen in scenario S with contrived/replayed telemetry); without
    # trace-scoping, the second node silently overwrites the first in this
    # dict and Step 1 below can resolve contains edges to the wrong trace's
    # node.  Nodes without a trace_id use "" as the trace key so single-trace
    # behaviour (the common case) is unchanged.
    span_id_to_node: dict[tuple[str, str], BehaviorNode] = {}
    for node in nodes.values():
        if node.primary_span_id:
            t_id = node.entity_keys.get("trace_id", "")
            span_id_to_node[(node.primary_span_id, t_id)] = node

    # Fix J: tool_use_id index is keyed by (tool_use_id, trace_id) to prevent
    # cross-trace false trigger edges when two concurrent traces share the same
    # tool_use_id.  Nodes without a trace_id use "" as the trace key so they
    # still group together (current single-trace behaviour is unchanged).
    #
    # tool_use_id_to_nodes: (tuid, trace_id) → list[node]
    # The flat `_tuid_flat` alias is kept for tiers that need to look up ALL
    # nodes for a tuid regardless of trace (currently unused in edge building,
    # reserved for future diagnostics).
    tool_use_id_to_nodes: dict[tuple[str, str], list[BehaviorNode]] = {}
    # request_id → node
    request_id_to_node: dict[str, BehaviorNode] = {}
    # prompt_id → list[node]
    prompt_id_to_nodes: dict[str, list[BehaviorNode]] = {}

    for node in nodes.values():
        tuid = node.entity_keys.get("tool_use_id")
        if tuid:
            # Use trace_id from entity_keys when available; "" otherwise.
            t_id = node.entity_keys.get("trace_id", "")
            tool_use_id_to_nodes.setdefault((tuid, t_id), []).append(node)

        rid = node.entity_keys.get("request_id")
        if rid and rid not in request_id_to_node:
            request_id_to_node[rid] = node

        pid = node.entity_keys.get("prompt_id")
        if pid:
            prompt_id_to_nodes.setdefault(pid, []).append(node)

    # node_id → event_sequence (from logs)
    node_id_to_seq = _build_event_sequence_index(logs)

    # ------------------------------------------------------------------
    # Step 1 — parent_span_id → contains (T7)
    # ------------------------------------------------------------------

    for span in spans:
        parent_span_id = _get_attr(span, "parent_span_id")
        child_span_id = _get_attr(span, "span_id")
        if not parent_span_id or not child_span_id:
            continue

        # A span's parent lives in the same OTel trace tree, so the child
        # span's own trace_id is the correct scope for both lookups.
        span_trace_id = str(_get_attr(span, "trace_id") or "")
        parent_node = span_id_to_node.get((parent_span_id, span_trace_id))
        child_node = span_id_to_node.get((child_span_id, span_trace_id))
        if parent_node is None or child_node is None:
            continue

        _add(
            CausalEdge(
                edge_id=f"contains:{parent_node.node_id}->{child_node.node_id}",
                source_node_id=parent_node.node_id,
                target_node_id=child_node.node_id,
                edge_type="contains",
                source_confidence="deterministic",
                confidence=1.0,
                direction_reason="structural containment via parent_span_id",
                evidence_keys=[
                    f"parent_span_id:{parent_span_id}",
                    f"span_id:{child_span_id}",
                ],
                session_id=parent_node.session_id or child_node.session_id,
                rule_id="CONTAINS",
            )
        )

    # ------------------------------------------------------------------
    # Step 2 — tool_use_id trigger chain (T8)
    # ------------------------------------------------------------------

    # Fix J: iterate over (tuid, trace_id) keys so each trace's nodes chain
    # only within the same trace; cross-trace false trigger edges are impossible.
    for (tuid, _trace_key), t_nodes in tool_use_id_to_nodes.items():
        decision: BehaviorNode | None = None
        execution: BehaviorNode | None = None
        result: BehaviorNode | None = None

        for n in t_nodes:
            if n.kind == "tool_decision":
                decision = n
            elif n.kind == "tool_execution":
                execution = n
            elif n.kind == "tool_result":
                result = n

        if decision is not None and execution is not None:
            _add(_make_tool_chain_edge(decision, execution, tuid, "decision → execution", "C2"))

        if execution is not None and result is not None:
            _add(_make_tool_chain_edge(execution, result, tuid, "execution → result", "C3"))

        if decision is not None and result is not None and execution is None:
            _add(
                _make_tool_chain_edge(
                    decision, result, tuid, "decision → result (missing execution)", "C2"
                )
            )

    # ------------------------------------------------------------------
    # Step 2b — tool_decision → permission_wait trigger edge (Change 3)
    # ------------------------------------------------------------------
    #
    # permission_wait nodes come from `claude_code.tool.blocked_on_user`
    # spans, which do NOT carry `tool_use_id` directly — only their PARENT
    # `claude_code.tool` span does (see spec §3.1 table: "tool_decision.
    # tool_use_id = tool.tool_use_id" AND "blocked_on_user.parent_span_id =
    # tool.span_id").  So the edge is resolved in two hops:
    #   1. permission_wait span → parent_span_id → parent `claude_code.tool`
    #      span → that span's `tool_use_id` attribute.
    #   2. tool_use_id (+ trace_id, Fix J convention) → tool_decision node.
    #
    # This mirrors Step 2's tool_use_id-indexed lookup so cross-trace safety
    # is preserved: a permission_wait span is only linked to a tool_decision
    # sharing both the same tool_use_id AND the same trace_id.
    for span in spans:
        if _get_attr(span, "span_name") != "claude_code.tool.blocked_on_user":
            continue

        pw_span_id = _get_attr(span, "span_id")
        if not pw_span_id:
            continue
        pw_trace_id = str(_get_attr(span, "trace_id") or "")
        pw_node = span_id_to_node.get((pw_span_id, pw_trace_id))
        if pw_node is None or pw_node.kind != "permission_wait":
            continue

        parent_span_id = _get_attr(span, "parent_span_id")
        if not parent_span_id:
            continue
        parent_span = span_by_id_raw.get(parent_span_id)
        if parent_span is None:
            continue
        if _get_attr(parent_span, "span_name") != "claude_code.tool":
            continue

        parent_attrs = _get_attr(parent_span, "attributes_json") or {}
        if not isinstance(parent_attrs, dict):
            continue
        tuid = parent_attrs.get("tool_use_id")
        if not tuid:
            continue

        # Trace-scoped lookup (Fix J convention): prefer the permission_wait
        # node's own trace_id; fall back to the parent tool span's trace_id.
        pw_trace = pw_node.entity_keys.get("trace_id") or str(
            _get_attr(parent_span, "trace_id") or ""
        )
        candidates = tool_use_id_to_nodes.get((str(tuid), pw_trace), [])
        decision_node: BehaviorNode | None = None
        for c in candidates:
            if c.kind == "tool_decision":
                decision_node = c
                break

        if decision_node is None:
            continue

        _add(
            CausalEdge(
                edge_id=f"trigger:{decision_node.node_id}->{pw_node.node_id}",
                source_node_id=decision_node.node_id,
                target_node_id=pw_node.node_id,
                edge_type="trigger",
                source_confidence="deterministic",
                confidence=1.0,
                direction_reason=(
                    "tool_decision.tool_use_id = tool.tool_use_id AND "
                    "blocked_on_user.parent_span_id = tool.span_id"
                ),
                evidence_keys=[
                    f"tool_use_id:{tuid}",
                    f"parent_span_id:{parent_span_id}",
                ],
                session_id=decision_node.session_id or pw_node.session_id,
                rule_id="C2.5",
            )
        )

    # ------------------------------------------------------------------
    # Step 3 — api_response_body edges (T9)
    # ------------------------------------------------------------------

    for log in logs:
        attrs = _get_attr(log, "attributes_json") or {}
        if not isinstance(attrs, dict):
            attrs = {}

        if attrs.get("event.name") != "api_request":
            continue

        request_id = attrs.get("request_id")
        if not request_id:
            continue

        llm_node = request_id_to_node.get(str(request_id))
        if llm_node is None:
            continue

        body = _get_attr(log, "log_body_json") or {}
        if not isinstance(body, dict):
            continue

        content = body.get("content")
        if not isinstance(content, list):
            continue

        for block in content:
            if not isinstance(block, dict):
                continue
            if block.get("type") != "tool_use":
                continue
            tool_id = block.get("id")
            if not tool_id:
                continue

            # Fix J: look up using (tuid, trace_id) key so that the llm_node's
            # trace is used to restrict which tool_decision is eligible.  If
            # llm_node has no trace_id, fall back to "" (single-trace behaviour).
            llm_trace = llm_node.entity_keys.get("trace_id", "")
            tool_nodes = tool_use_id_to_nodes.get((str(tool_id), llm_trace), [])
            tool_decision: BehaviorNode | None = None
            for tn in tool_nodes:
                if tn.kind == "tool_decision":
                    tool_decision = tn
                    break

            if tool_decision is not None:
                _add(
                    CausalEdge(
                        edge_id=f"trigger:{llm_node.node_id}->{tool_decision.node_id}",
                        source_node_id=llm_node.node_id,
                        target_node_id=tool_decision.node_id,
                        edge_type="trigger",
                        source_confidence="deterministic",
                        confidence=1.0,
                        direction_reason=(
                            "api_response_body tool_use block links llm_decision → tool_decision"
                        ),
                        evidence_keys=[
                            f"request_id:{request_id}",
                            f"tool_use_id:{tool_id}",
                        ],
                        session_id=llm_node.session_id or tool_decision.session_id,
                        rule_id="C1",
                    )
                )

            # ---- D4: llm_decision --dataflow--> tool_execution ----
            # Same tool_use block as C1 above: the LLM's response `input` IS
            # the tool call's parameters, i.e. data produced by the
            # llm_decision node flows directly into the tool_execution node
            # that consumes it as its call arguments.  Resolved via the same
            # (tool_use_id, trace_id) index as C1/tier ① dataflow.
            tool_execution: BehaviorNode | None = None
            for tn in tool_nodes:
                if tn.kind == "tool_execution":
                    tool_execution = tn
                    break

            if tool_execution is not None:
                _add(
                    CausalEdge(
                        edge_id=f"dataflow:{llm_node.node_id}->{tool_execution.node_id}",
                        source_node_id=llm_node.node_id,
                        target_node_id=tool_execution.node_id,
                        edge_type="dataflow",
                        source_confidence="deterministic",
                        confidence=1.0,
                        direction_reason=(
                            "api_response_body tool_use block: LLM output input "
                            "is the tool_execution's call arguments"
                        ),
                        evidence_keys=[
                            f"request_id:{request_id}",
                            f"tool_use_id:{tool_id}",
                        ],
                        session_id=llm_node.session_id or tool_execution.session_id,
                        rule_id="D4",
                    )
                )

    # ------------------------------------------------------------------
    # Step 4 — turn-structure edges (T9)
    # ------------------------------------------------------------------
    #
    # Fix K (C5 over-connection): when the next llm_decision's api_request
    # body is available and parseable, we can determine which tool_use_ids it
    # actually consumed.  Skip the C5 heuristic trigger for those tool_results
    # because Tier-① dataflow (Step 5) already captures the causal link with
    # higher confidence.  For tool_results whose tool_use_id is NOT in the
    # consumed set (unknown / body absent / truncated), keep the C5 edge
    # (recall-preserving fallback).
    #
    # Pre-compute consumed_tuids_per_prompt from api_request log bodies.
    # prompt_id → set[tool_use_id] confirmed consumed by any llm_decision in
    # that prompt.  Only populated when the body includes a parseable "messages"
    # list with tool_result blocks.
    #
    # Also track prompts_with_body: set of prompt_ids for which at least one
    # api_request body with a "messages" list was successfully parsed.  This
    # lets Step 4 know when to trust the consumed set as exhaustive — if the
    # body is absent or unparseable, the consumed set is empty but we CANNOT
    # infer that a tool_result was unconsumed (recall-preserving fallback).
    consumed_tuids_per_prompt: dict[str, set[str]] = {}
    prompts_with_parseable_body: set[str] = set()
    for log in logs:
        attrs = _get_attr(log, "attributes_json") or {}
        if not isinstance(attrs, dict):
            attrs = {}
        if attrs.get("event.name") != "api_request":
            continue
        prompt_id_key: str | None = attrs.get("prompt.id")
        if not prompt_id_key:
            continue
        body = _get_attr(log, "log_body_json") or {}
        if not isinstance(body, dict):
            continue
        messages = body.get("messages")
        if not isinstance(messages, list):
            continue
        # Body IS parseable for this prompt — mark it even if messages is empty
        # or contains no tool-role blocks.
        prompts_with_parseable_body.add(str(prompt_id_key))
        refs = _tool_result_refs_from_messages(messages)
        if refs:
            consumed_tuids_per_prompt.setdefault(str(prompt_id_key), set()).update(refs)

    for prompt_id, p_nodes in prompt_id_to_nodes.items():
        # Sort by event_sequence; nodes without a sequence sort to the end.
        sorted_nodes = sorted(
            p_nodes,
            key=lambda n: node_id_to_seq.get(n.node_id, float("inf")),
        )
        # Consumed tuids for this prompt (may be empty if body unavailable).
        prompt_consumed: set[str] = consumed_tuids_per_prompt.get(prompt_id, set())
        # Whether the body for this prompt was successfully parsed.
        body_available = prompt_id in prompts_with_parseable_body

        for i in range(len(sorted_nodes)):
            if sorted_nodes[i].kind != "tool_result":
                continue
            # Find the next llm_decision in sequence within the same prompt.
            src = sorted_nodes[i]

            # Fix K: gate C5 trigger on what the api_request body tells us.
            #
            # The C5 edge (tool_result → next llm_decision) is a TRIGGER edge:
            # per spec §3.1 it models the cross-turn causal link, and the query
            # layer (why_event / counterfactual / root_cause) traverses ONLY
            # trigger edges.  It must therefore survive for results that the
            # next llm actually consumed — even though a tier-① dataflow edge
            # also covers the same pair (trigger and dataflow are distinct
            # semantics and are allowed to coexist).
            #
            # Three cases for a tool_result with tuid=T in prompt P:
            #
            # 1. Body available AND T in consumed set (referenced in the next
            #    llm's api_request messages):
            #    → EMIT C5 trigger; this is the true cross-turn causal edge.
            #
            # 2. Body available AND T NOT in consumed set (proven unconsumed):
            #    → SUPPRESS C5; this result was NOT consumed by the next llm,
            #      so the heuristic trigger would be a false positive (Finding K).
            #
            # 3. Body unavailable / unparseable (body_available=False):
            #    → EMIT C5 for all (recall-preserving fallback) — we cannot
            #      distinguish consumed from unconsumed under truncation.
            #
            # When tuid is absent on the tool_result node, cases 1/2 cannot be
            # decided; fall through to emit C5 (conservative recall).
            src_tuid = src.entity_keys.get("tool_use_id")
            if body_available and src_tuid and src_tuid not in prompt_consumed:
                # Case 2: body is authoritative and proves this result was
                # NOT consumed by the next llm → suppress the false trigger.
                continue

            for j in range(i + 1, len(sorted_nodes)):
                tgt = sorted_nodes[j]
                if tgt.kind == "llm_decision":
                    _add(
                        CausalEdge(
                            edge_id=f"trigger:{src.node_id}->{tgt.node_id}",
                            source_node_id=src.node_id,
                            target_node_id=tgt.node_id,
                            edge_type="trigger",
                            source_confidence="heuristic",
                            confidence=0.7,
                            direction_reason=(
                                f"tool_result → next llm_decision in same prompt {prompt_id}"
                            ),
                            evidence_keys=[f"prompt_id:{prompt_id}"],
                            session_id=src.session_id or tgt.session_id,
                            rule_id="C4",
                        )
                    )
                    break

    # ------------------------------------------------------------------
    # Step 5 — dataflow edges (改动 3)
    # ------------------------------------------------------------------

    # Build a span-attribute index: tool_use_id → file_path (from span attrs).
    # tool spans carry file_path in attributes_json; log records generally do not.
    tuid_to_file_path: dict[str, str] = {}
    for span in spans:
        attrs = _get_attr(span, "attributes_json") or {}
        if not isinstance(attrs, dict):
            continue
        tuid = attrs.get("tool_use_id")
        fp = attrs.get("file_path")
        if tuid and fp:
            tuid_to_file_path[str(tuid)] = str(fp)

    # Also index tool_name per tool_use_id (from log attributes_json).
    tuid_to_tool_name: dict[str, str] = {}
    for log in logs:
        attrs = _get_attr(log, "attributes_json") or {}
        if not isinstance(attrs, dict):
            continue
        tuid = attrs.get("tool_use_id")
        tn = attrs.get("tool_name")
        if tuid and tn:
            tuid_to_tool_name[str(tuid)] = str(tn)
    # Supplement from span attrs
    for span in spans:
        attrs = _get_attr(span, "attributes_json") or {}
        if not isinstance(attrs, dict):
            continue
        tuid = attrs.get("tool_use_id")
        tn = attrs.get("tool_name")
        if tuid and tn and tuid not in tuid_to_tool_name:
            tuid_to_tool_name[str(tuid)] = str(tn)

    # Helper: pairwise ordering comparison between two nodes.
    #
    # `node.node_id -> event.sequence` is an integer log-sequence number;
    # `node.when_start` is a nanosecond span timestamp. These are NOT the
    # same unit/scale, so comparing a sequence number from one node against
    # a nanosecond timestamp from another (e.g. one side log-derived, the
    # other span-only) can give meaningless ordering results.
    #
    # Rule: if BOTH nodes have an event.sequence, compare sequence values
    # (most reliable — the common case where both nodes come from the same
    # log source). If EITHER side lacks a sequence, fall back to comparing
    # `when_start` for BOTH sides (never mix sequence for one side and
    # when_start for the other).
    def _order_lt(a: BehaviorNode, b: BehaviorNode) -> bool:
        """True if *a* is ordered strictly before *b*."""
        seq_a = node_id_to_seq.get(a.node_id)
        seq_b = node_id_to_seq.get(b.node_id)
        if seq_a is not None and seq_b is not None:
            return seq_a < seq_b
        return a.when_start < b.when_start

    def _order_max(nodes: list[BehaviorNode]) -> BehaviorNode:
        """Return the node ordered latest among *nodes* (pairwise-consistent)."""
        best = nodes[0]
        for n in nodes[1:]:
            if _order_lt(best, n):
                best = n
        return best

    def _order_min(nodes: list[BehaviorNode]) -> BehaviorNode:
        """Return the node ordered earliest among *nodes* (pairwise-consistent)."""
        best = nodes[0]
        for n in nodes[1:]:
            if _order_lt(n, best):
                best = n
        return best

    # ---- Tier ①: reference-id dataflow (tool_use_id in api_request messages) ----
    # Parse api_request log bodies to find which tool_use_ids are referenced in
    # messages (as tool_result blocks in the request).  These represent the LLM
    # consuming the results of specific tool calls.
    # A→B: tool_result(tuid) → llm_decision that references tuid in its request body.
    for log in logs:
        attrs = _get_attr(log, "attributes_json") or {}
        if not isinstance(attrs, dict):
            attrs = {}
        if attrs.get("event.name") != "api_request":
            continue

        body = _get_attr(log, "log_body_json") or {}
        if not isinstance(body, dict):
            continue

        messages = body.get("messages")
        if not isinstance(messages, list):
            continue

        request_id = attrs.get("request_id")
        if not request_id:
            continue

        llm_node = request_id_to_node.get(str(request_id))
        if llm_node is None:
            continue

        # Collect tool_use_ids referenced in request messages as tool_result blocks.
        referenced_tuids = _tool_result_refs_from_messages(messages)

        for ref_tuid in referenced_tuids:
            # Fix J: use trace-scoped key; fall back to "" for single-trace.
            llm_trace = llm_node.entity_keys.get("trace_id", "")
            tool_nodes = tool_use_id_to_nodes.get((ref_tuid, llm_trace), [])
            result_node: BehaviorNode | None = None
            for tn in tool_nodes:
                if tn.kind == "tool_result":
                    result_node = tn
                    break
            if result_node is None:
                continue

            # Direction check: result must precede the llm_decision
            if not _order_lt(result_node, llm_node):
                continue

            edge_id = f"dataflow:{result_node.node_id}->{llm_node.node_id}"
            _add(
                CausalEdge(
                    edge_id=edge_id,
                    source_node_id=result_node.node_id,
                    target_node_id=llm_node.node_id,
                    edge_type="dataflow",
                    source_confidence="deterministic",
                    confidence=1.0,
                    direction_reason=(
                        f"tool_result(tool_use_id:{ref_tuid}) referenced in "
                        f"api_request messages of llm_decision"
                    ),
                    evidence_keys=[f"tool_use_id:{ref_tuid}"],
                    session_id=result_node.session_id or llm_node.session_id,
                    rule_id="D1",
                )
            )

    # ---- D5: value-trace dataflow (tool_result output → tool_execution input) ----
    #
    # Direct evidence of a real data dependency: if a parameter VALUE passed
    # into a tool_execution's call arguments appears verbatim inside the
    # output of an earlier tool_result, that earlier tool_result's content
    # was almost certainly read/copied to produce this call — a much
    # stronger signal than D2's path-only match.  Confidence is
    # "deterministic" because the join (substring containment) is directly
    # verifiable from the recorded data, unlike D2's assumption that same
    # file_path implies data flow.
    #
    # d5_hit_pairs is exposed to Tier ② below so D2 can suppress path-match
    # edges for node pairs that D5 already explained with real content
    # evidence (rule-level supersession — see build_edges docstring point 5).
    d5_hit_pairs: set[tuple[str, str]] = set()

    def _collect_string_values(value: Any) -> list[str]:
        """Recursively flatten a JSON-like value into its string leaves.

        Only string leaves participate in D5 matching — numbers/bools/None
        are not useful substrings and would produce noisy short matches.
        """
        out: list[str] = []
        if isinstance(value, str):
            out.append(value)
        elif isinstance(value, dict):
            for v in value.values():
                out.extend(_collect_string_values(v))
        elif isinstance(value, list):
            for v in value:
                out.extend(_collect_string_values(v))
        return out

    def _tool_result_output_text(tuid: str, trace_key: str) -> str | None:
        """Return the tool_result output/content text for *tuid*, or None.

        Mirrors how D1/C1 read log bodies: the ``tool_result`` log event's
        ``log_body_json`` carries the tool's output under ``content`` (or
        ``output`` in some producers).  Only log records are consulted since
        spans do not carry output text.
        """
        for log in logs:
            attrs = _get_attr(log, "attributes_json") or {}
            if not isinstance(attrs, dict):
                continue
            if attrs.get("event.name") != "tool_result":
                continue
            if str(attrs.get("tool_use_id") or "") != tuid:
                continue
            log_trace = str(_get_attr(log, "trace_id") or "")
            if trace_key and log_trace and log_trace != trace_key:
                continue
            body = _get_attr(log, "log_body_json") or {}
            if not isinstance(body, dict):
                continue
            text = body.get("content")
            if isinstance(text, str) and text:
                return text
            if text is None:
                text = body.get("output")
                if isinstance(text, str) and text:
                    return text
        return None

    # Minimum value length to consider for substring matching.  This is a
    # noise-reduction implementation detail (short values like "true", "1",
    # single path segments, etc. produce spurious matches), not a tunable
    # confidence knob — the edge's source_confidence stays "deterministic"
    # regardless of this threshold because the containment check itself is
    # exact/provable.
    _D5_MIN_VALUE_LEN = 8

    for log in logs:
        attrs = _get_attr(log, "attributes_json") or {}
        if not isinstance(attrs, dict):
            attrs = {}
        if attrs.get("event.name") != "api_request":
            continue

        body = _get_attr(log, "log_body_json") or {}
        if not isinstance(body, dict):
            continue

        content = body.get("content")
        if not isinstance(content, list):
            continue

        request_id = attrs.get("request_id")
        llm_node = request_id_to_node.get(str(request_id)) if request_id else None
        # D5, like D2, is scoped to the same session/prompt_id as the LLM
        # call that issued this tool_use block.
        prompt_scope = attrs.get("prompt.id")

        for block in content:
            if not isinstance(block, dict):
                continue
            if block.get("type") != "tool_use":
                continue
            tool_use_id = block.get("id")
            if not tool_use_id:
                continue
            tool_input = block.get("input")
            if not isinstance(tool_input, dict):
                continue

            llm_trace = llm_node.entity_keys.get("trace_id", "") if llm_node else ""
            exec_nodes = tool_use_id_to_nodes.get((str(tool_use_id), llm_trace), [])
            exec_node: BehaviorNode | None = None
            for tn in exec_nodes:
                if tn.kind == "tool_execution":
                    exec_node = tn
                    break
            if exec_node is None:
                continue
            if prompt_scope and exec_node.entity_keys.get("prompt_id") not in (
                None,
                str(prompt_scope),
            ):
                continue

            for param_name, raw_value in tool_input.items():
                for value in _collect_string_values(raw_value):
                    if len(value) < _D5_MIN_VALUE_LEN:
                        continue

                    # Search all tool_result nodes (any tool_use_id) that
                    # precede this tool_execution in the same trace scope for
                    # a verbatim occurrence of `value` in their output text.
                    for (src_tuid, src_trace_key), src_nodes in tool_use_id_to_nodes.items():
                        if src_tuid == str(tool_use_id):
                            continue  # a call can't source its own value
                        if llm_trace and src_trace_key and src_trace_key != llm_trace:
                            continue
                        result_node: BehaviorNode | None = None
                        for tn in src_nodes:
                            if tn.kind == "tool_result":
                                result_node = tn
                                break
                        if result_node is None:
                            continue
                        if not _order_lt(result_node, exec_node):
                            continue  # must be earlier than the consuming call

                        output_text = _tool_result_output_text(src_tuid, src_trace_key)
                        if not output_text or value not in output_text:
                            continue

                        pair = (result_node.node_id, exec_node.node_id)
                        edge_id = f"dataflow:{result_node.node_id}->{exec_node.node_id}"
                        _add(
                            CausalEdge(
                                edge_id=edge_id,
                                source_node_id=result_node.node_id,
                                target_node_id=exec_node.node_id,
                                edge_type="dataflow",
                                source_confidence="deterministic",
                                confidence=1.0,
                                direction_reason=(
                                    f"tool_execution call argument '{param_name}' "
                                    f"value appears verbatim in an earlier "
                                    f"tool_result(tool_use_id:{src_tuid}) output"
                                ),
                                evidence_keys=[
                                    f"value_match:{param_name}",
                                    f"tool_use_id:{src_tuid}",
                                ],
                                session_id=result_node.session_id or exec_node.session_id,
                                rule_id="D5",
                            )
                        )
                        d5_hit_pairs.add(pair)

    # ---- Tier ②: resource-path dataflow (file_path match) ----
    # Read-type tools → write/exec-type tools sharing the same file_path.
    _READ_TOOLS = {"Read", "Grep", "Glob"}
    _WRITE_TOOLS = {"Edit", "Write", "Bash"}

    # Collect all tool_result nodes that come from read-type tools with a file_path.
    # Group by file_path: file_path → list of tool_result nodes.
    # Fix J: unpack (tuid, trace_key) tuple from the new index key.
    read_results_by_path: dict[str, list[BehaviorNode]] = {}
    for (tuid, _trace_key), t_nodes in tool_use_id_to_nodes.items():
        tool_name = tuid_to_tool_name.get(tuid)
        if tool_name not in _READ_TOOLS:
            continue
        fp = tuid_to_file_path.get(tuid)
        if not fp:
            continue
        result_node: BehaviorNode | None = None
        for tn in t_nodes:
            if tn.kind == "tool_result":
                result_node = tn
                break
        # If no tool_result, use the tool_execution or tool_decision node as source
        if result_node is None:
            for tn in t_nodes:
                if tn.kind in ("tool_execution", "tool_decision"):
                    result_node = tn
                    break
        if result_node is None:
            continue
        read_results_by_path.setdefault(fp, []).append(result_node)

    # Collect write-type tool nodes with a file_path.
    # file_path → list of tool_decision or tool_execution nodes.
    # Fix J: unpack (tuid, trace_key) tuple from the new index key.
    write_nodes_by_path: dict[str, list[BehaviorNode]] = {}
    for (tuid, _trace_key), t_nodes in tool_use_id_to_nodes.items():
        tool_name = tuid_to_tool_name.get(tuid)
        if tool_name not in _WRITE_TOOLS:
            continue
        fp = tuid_to_file_path.get(tuid)
        if not fp:
            continue
        # Use tool_execution if available, else tool_decision
        write_node: BehaviorNode | None = None
        for tn in t_nodes:
            if tn.kind == "tool_execution":
                write_node = tn
                break
        if write_node is None:
            for tn in t_nodes:
                if tn.kind == "tool_decision":
                    write_node = tn
                    break
        if write_node is None:
            continue
        write_nodes_by_path.setdefault(fp, []).append(write_node)

    for fp, write_entries in write_nodes_by_path.items():
        read_entries = read_results_by_path.get(fp)
        if not read_entries:
            continue

        for write_node in write_entries:
            # Find all read nodes that precede this write node.
            preceding_reads = [rn for rn in read_entries if _order_lt(rn, write_node)]
            if not preceding_reads:
                continue

            # Per spec: among multiple readers before the write, pick the latest
            # (closest in time) — or list all as heuristic candidates.
            # We pick the single latest read for a clean edge (less noise).
            latest_read_node = _order_max(preceding_reads)

            # D2 suppression: if D5 already established a deterministic
            # value-trace dataflow edge for this exact (source, target) pair,
            # the path-match heuristic is redundant (rule-level supersession)
            # — skip it rather than emitting two dataflow edges that make the
            # same directional claim at different confidence tiers.
            if (latest_read_node.node_id, write_node.node_id) in d5_hit_pairs:
                continue

            edge_id = f"dataflow:{latest_read_node.node_id}->{write_node.node_id}"
            _add(
                CausalEdge(
                    edge_id=edge_id,
                    source_node_id=latest_read_node.node_id,
                    target_node_id=write_node.node_id,
                    edge_type="dataflow",
                    source_confidence="heuristic",
                    confidence=0.7,
                    direction_reason=(
                        f"read-type tool precedes write-type tool on same "
                        f"file_path:{fp} (ordered by event.sequence/start_time)"
                    ),
                    evidence_keys=[f"file_path:{fp}"],
                    session_id=latest_read_node.session_id or write_node.session_id,
                    ambiguity_reason="path_match_not_content",
                    rule_id="D2",
                )
            )

    # ---- D6: write-then-read dataflow (environment/filesystem channel) ----
    #
    # D2 only covers "read precedes write" (data copied INTO a file). This
    # rule covers the opposite temporal order: a write-type tool
    # (Edit/Write/Bash) executes first, and a LATER read-type tool
    # (Read/Grep/Glob) observes the same file_path — the writer's output
    # reached the reader only through the filesystem, so data flows
    # write's tool_execution → read's tool_execution.  Like D2 this is a
    # path-only match (no content verification), hence heuristic confidence
    # with the same ambiguity_reason.  Direction is decided with the same
    # _order_lt helper used throughout this function.
    write_exec_by_path: dict[str, list[BehaviorNode]] = {}
    for (tuid, _trace_key), t_nodes in tool_use_id_to_nodes.items():
        tool_name = tuid_to_tool_name.get(tuid)
        if tool_name not in _WRITE_TOOLS:
            continue
        fp = tuid_to_file_path.get(tuid)
        if not fp:
            continue
        for tn in t_nodes:
            if tn.kind == "tool_execution":
                write_exec_by_path.setdefault(fp, []).append(tn)
                break

    read_exec_by_path: dict[str, list[BehaviorNode]] = {}
    for (tuid, _trace_key), t_nodes in tool_use_id_to_nodes.items():
        tool_name = tuid_to_tool_name.get(tuid)
        if tool_name not in _READ_TOOLS:
            continue
        fp = tuid_to_file_path.get(tuid)
        if not fp:
            continue
        for tn in t_nodes:
            if tn.kind == "tool_execution":
                read_exec_by_path.setdefault(fp, []).append(tn)
                break

    for fp, write_execs in write_exec_by_path.items():
        read_execs = read_exec_by_path.get(fp)
        if not read_execs:
            continue

        for read_exec in read_execs:
            # Find all write executions that precede this read.
            preceding_writes = [wn for wn in write_execs if _order_lt(wn, read_exec)]
            if not preceding_writes:
                continue

            # Symmetric to D2: pick the write closest in time before the read.
            latest_write_node = _order_max(preceding_writes)

            edge_id = f"dataflow:{latest_write_node.node_id}->{read_exec.node_id}"
            _add(
                CausalEdge(
                    edge_id=edge_id,
                    source_node_id=latest_write_node.node_id,
                    target_node_id=read_exec.node_id,
                    edge_type="dataflow",
                    source_confidence="heuristic",
                    confidence=0.7,
                    direction_reason=(
                        f"write-type tool precedes read-type tool on same "
                        f"file_path:{fp} (ordered by event.sequence/start_time); "
                        f"data flows through the filesystem"
                    ),
                    evidence_keys=[f"file_path:{fp}"],
                    session_id=latest_write_node.session_id or read_exec.session_id,
                    ambiguity_reason="path_match_not_content",
                    rule_id="D6",
                )
            )

    # ---- D7: prompt → llm_decision dataflow (user prompt text enters context) ----
    #
    # The user's prompt text is part of the LLM's input context. The first
    # llm_decision in a session consumes the prompt directly. Evidence: the
    # api_request body's messages array contains a user-role message with
    # the prompt text, or prompt_id grouping links them.
    #
    # This is deterministic because the prompt_id join is a provable key match.
    prompt_to_llm_pairs: set[tuple[str, str]] = set()
    for prompt_node in nodes.values():
        if prompt_node.kind != "prompt":
            continue
        prompt_id = prompt_node.entity_keys.get("prompt_id", "")
        if not prompt_id:
            continue
        # Find the first llm_decision with this prompt_id
        first_llm: BehaviorNode | None = None
        for llm_node in nodes.values():
            if llm_node.kind != "llm_decision":
                continue
            if llm_node.entity_keys.get("prompt_id") != prompt_id:
                continue
            if first_llm is None or _order_lt(llm_node, first_llm):
                first_llm = llm_node
        if first_llm is None:
            continue

        pair = (prompt_node.node_id, first_llm.node_id)
        if pair in prompt_to_llm_pairs:
            continue
        prompt_to_llm_pairs.add(pair)

        edge_id = f"dataflow:{prompt_node.node_id}->{first_llm.node_id}"
        _add(
            CausalEdge(
                edge_id=edge_id,
                source_node_id=prompt_node.node_id,
                target_node_id=first_llm.node_id,
                edge_type="dataflow",
                source_confidence="deterministic",
                confidence=1.0,
                direction_reason=(
                    "prompt_id grouping: user prompt text flows into first llm_decision's context"
                ),
                evidence_keys=[f"prompt_id:{prompt_id}"],
                session_id=prompt_node.session_id or first_llm.session_id,
                rule_id="D7",
            )
        )

    # ---- D8: prompt → tool_execution value-provenance (user text → tool param) ----
    #
    # If a string parameter value (≥8 chars) passed into a tool_execution's
    # call arguments appears verbatim in the user's original prompt text, that
    # prompt is the proven source of the value. This is the prompt-source
    # variant of D5 (which traces tool_result → tool_execution).
    #
    # Deterministic because substring containment is directly verifiable.
    # We extract prompt text from user_prompt logs and match against tool_use
    # input parameters in api_request bodies.
    prompt_texts: dict[str, str] = {}
    for log in logs:
        attrs = _get_attr(log, "attributes_json") or {}
        if not isinstance(attrs, dict):
            continue
        if attrs.get("event.name") != "user_prompt":
            continue
        prompt_id = attrs.get("prompt.id")
        if not prompt_id:
            continue
        body = _get_attr(log, "log_body_json") or {}
        if not isinstance(body, dict):
            continue
        text = body.get("text")
        if isinstance(text, str) and text:
            prompt_texts[str(prompt_id)] = text

    for log in logs:
        attrs = _get_attr(log, "attributes_json") or {}
        if not isinstance(attrs, dict):
            continue
        if attrs.get("event.name") != "api_request":
            continue

        body = _get_attr(log, "log_body_json") or {}
        if not isinstance(body, dict):
            continue
        content = body.get("content")
        if not isinstance(content, list):
            continue

        prompt_id = attrs.get("prompt.id")
        if not prompt_id:
            continue
        prompt_text = prompt_texts.get(str(prompt_id))
        if not prompt_text:
            continue

        for block in content:
            if not isinstance(block, dict):
                continue
            if block.get("type") != "tool_use":
                continue
            tool_use_id = block.get("id")
            if not tool_use_id:
                continue
            tool_input = block.get("input")
            if not isinstance(tool_input, dict):
                continue

            # Find the tool_execution node for this tool_use_id
            llm_trace = str(_get_attr(log, "trace_id") or "")
            exec_nodes = tool_use_id_to_nodes.get((str(tool_use_id), llm_trace), [])
            exec_node: BehaviorNode | None = None
            for tn in exec_nodes:
                if tn.kind == "tool_execution":
                    exec_node = tn
                    break
            if exec_node is None:
                continue

            # Find the prompt node
            prompt_node: BehaviorNode | None = None
            for pn in nodes.values():
                if pn.kind == "prompt" and pn.entity_keys.get("prompt_id") == str(prompt_id):
                    prompt_node = pn
                    break
            if prompt_node is None:
                continue

            for param_name, raw_value in tool_input.items():
                for value in _collect_string_values(raw_value):
                    if len(value) < _D5_MIN_VALUE_LEN:
                        continue
                    if value not in prompt_text:
                        continue

                    edge_id = f"dataflow:{prompt_node.node_id}->{exec_node.node_id}"
                    _add(
                        CausalEdge(
                            edge_id=edge_id,
                            source_node_id=prompt_node.node_id,
                            target_node_id=exec_node.node_id,
                            edge_type="dataflow",
                            source_confidence="deterministic",
                            confidence=1.0,
                            direction_reason=(
                                f"tool_execution call argument '{param_name}' "
                                f"value appears verbatim in user prompt text"
                            ),
                            evidence_keys=[
                                f"value_match:{param_name}",
                                f"prompt_id:{prompt_id}",
                            ],
                            session_id=prompt_node.session_id or exec_node.session_id,
                            rule_id="D8",
                        )
                    )
                    # Once we find one match, we've established the edge;
                    # no need to check other parameters for this same pair.
                    break
                else:
                    continue
                break

    # ------------------------------------------------------------------
    # Step 6 — feedback edges (改动 4)
    # ------------------------------------------------------------------
    #
    # Fix #3: scope feedback edges to the same prompt_id.
    #
    # A feedback edge models a retry: a failing tool_result triggers a later
    # tool_decision for the same tool_name.  The original code used only
    # tool_name + temporal order, which produced false edges whenever the
    # same tool (e.g. Bash) appeared in two unrelated turns.
    #
    # New rule: the failing tool_result and the retry tool_decision must share
    # the same prompt_id (from entity_keys).  When prompt_id is absent on
    # either side, fall back to the original behaviour (no prompt_id filter)
    # but lower confidence is already heuristic=0.7 — no change there.

    # Collect all tool_result nodes with success="false".
    # failed_results: list of (tool_name, prompt_id_or_None, tool_result node)
    failed_results: list[
        tuple[str, str | None, BehaviorNode, tuple[str | None, str | None]]
    ] = []
    for log in logs:
        attrs = _get_attr(log, "attributes_json") or {}
        if not isinstance(attrs, dict):
            continue
        if attrs.get("event.name") != "tool_result":
            continue
        if attrs.get("success") != "false":
            continue
        tool_name = attrs.get("tool_name")
        if not tool_name:
            continue
        tuid = attrs.get("tool_use_id")
        if not tuid:
            continue
        fail_prompt_id: str | None = attrs.get("prompt.id") or None
        # Fix J: use trace-scoped lookup.
        t_id = str(_get_attr(log, "trace_id") or "")
        result_node: BehaviorNode | None = None
        for tn in tool_use_id_to_nodes.get((str(tuid), t_id), []):
            if tn.kind == "tool_result":
                result_node = tn
                break
        if result_node is None:
            continue
        failed_results.append(
            (str(tool_name), fail_prompt_id, result_node, _retry_identity_from_attrs(attrs))
        )

    # Collect all tool_decision nodes, keyed by (tool_name, prompt_id_or_None).
    # decisions_by_tool_prompt: (tool_name, prompt_id | None) → list of nodes
    decisions_by_tool_prompt: dict[
        tuple[str, str | None], list[tuple[BehaviorNode, tuple[str | None, str | None]]]
    ] = {}
    for log in logs:
        attrs = _get_attr(log, "attributes_json") or {}
        if not isinstance(attrs, dict):
            continue
        if attrs.get("event.name") != "tool_decision":
            continue
        tool_name = attrs.get("tool_name")
        if not tool_name:
            continue
        tuid = attrs.get("tool_use_id")
        if not tuid:
            continue
        dec_prompt_id: str | None = attrs.get("prompt.id") or None
        # Fix J: use trace-scoped lookup.
        t_id = str(_get_attr(log, "trace_id") or "")
        decision_node: BehaviorNode | None = None
        for tn in tool_use_id_to_nodes.get((str(tuid), t_id), []):
            if tn.kind == "tool_decision":
                decision_node = tn
                break
        if decision_node is None:
            continue
        decisions_by_tool_prompt.setdefault((str(tool_name), dec_prompt_id), []).append(
            (decision_node, _retry_identity_from_attrs(attrs))
        )

    for tool_name, fail_pid, fail_node, fail_identity in failed_results:
        # Fix #3: when prompt_id is known on both sides, restrict to same prompt.
        # When either side lacks prompt_id (None), fall back to tool_name-only
        # matching (original behaviour preserved for incomplete telemetry).
        if fail_pid is not None:
            # Prefer same-prompt candidates; only those have structural evidence.
            candidate_lists = [
                decisions_by_tool_prompt.get((tool_name, fail_pid), []),
            ]
            # Build evidence_keys with prompt_id for clarity.
            extra_evidence: list[str] = [f"prompt_id:{fail_pid}"]
        else:
            # No prompt_id available — search all decisions for this tool_name
            # across all prompt_ids (original broad behaviour).
            candidate_lists = [
                entries
                for (tname, _pid), entries in decisions_by_tool_prompt.items()
                if tname == tool_name
            ]
            extra_evidence = []

        retry_candidates: list[BehaviorNode] = []
        for entries in candidate_lists:
            for d_node, d_identity in entries:
                # 关键收窄：除了 tool_name / prompt_id，还要真实身份相符
                # （Bash 同命令，或文件类同文件）。Task/TaskOutput/MCP 这类身份坍缩
                # 工具配不出身份 -> 不建反馈边 -> 不再有寄生 loop region。
                if not _feedback_identity_matches(fail_identity, d_identity):
                    continue
                if _order_lt(fail_node, d_node):
                    retry_candidates.append(d_node)

        if not retry_candidates:
            continue

        # Pick the earliest subsequent tool_decision for this tool_name as retry.
        retry_node = _order_min(retry_candidates)

        edge_id = f"feedback:{fail_node.node_id}->{retry_node.node_id}"
        _add(
            CausalEdge(
                edge_id=edge_id,
                source_node_id=fail_node.node_id,
                target_node_id=retry_node.node_id,
                edge_type="feedback",
                source_confidence="heuristic",
                confidence=0.7,
                direction_reason=(
                    f"tool_result with success=false precedes a later tool_decision "
                    f"for the same tool_name:{tool_name}"
                ),
                evidence_keys=["success:false", f"tool_name:{tool_name}"] + extra_evidence,
                session_id=fail_node.session_id or retry_node.session_id,
                rule_id="FB1",
            )
        )

    # ------------------------------------------------------------------
    # Step 7 — prompt context fallback contains edges
    # ------------------------------------------------------------------
    #
    # Real Claude Code logs often carry prompt.id on log-only records while
    # their span-side children carry only trace/parent_span_id.  When the
    # interaction span is missing or a log-only hook has no span parent, the
    # strict parent_span_id rule above leaves otherwise related nodes outside
    # any prompt component.  Add the minimum deterministic context edge needed
    # to attach such components back to their prompt, using explicit prompt_id
    # first, and unique same-trace prompt as a fallback.
    prompt_nodes = [node for node in nodes.values() if node.kind == "prompt"]
    prompt_by_prompt_id: dict[str, BehaviorNode] = {}
    prompts_by_trace: dict[str, list[BehaviorNode]] = {}
    for prompt_node in prompt_nodes:
        pid = prompt_node.entity_keys.get("prompt_id")
        if pid and pid not in prompt_by_prompt_id:
            prompt_by_prompt_id[pid] = prompt_node
        trace_id = prompt_node.entity_keys.get("trace_id")
        if trace_id:
            prompts_by_trace.setdefault(trace_id, []).append(prompt_node)

    if prompt_nodes:
        undirected: dict[str, set[str]] = {node_id: set() for node_id in nodes}
        for edge in _edges.values():
            undirected.setdefault(edge.source_node_id, set()).add(edge.target_node_id)
            undirected.setdefault(edge.target_node_id, set()).add(edge.source_node_id)

        seen_components: set[str] = set()
        for start_node_id in nodes:
            if start_node_id in seen_components:
                continue
            stack = [start_node_id]
            seen_components.add(start_node_id)
            component: list[BehaviorNode] = []
            while stack:
                current_id = stack.pop()
                current = nodes[current_id]
                component.append(current)
                for nxt in undirected.get(current_id, set()):
                    if nxt not in seen_components:
                        seen_components.add(nxt)
                        stack.append(nxt)

            if any(node.kind == "prompt" for node in component):
                continue

            candidates: list[tuple[BehaviorNode, BehaviorNode, str]] = []
            prompt_ids = sorted(
                {
                    node.entity_keys.get("prompt_id", "")
                    for node in component
                    if node.entity_keys.get("prompt_id")
                }
            )
            for pid in prompt_ids:
                prompt_node = prompt_by_prompt_id.get(pid)
                if prompt_node is None:
                    continue
                matching_nodes = [
                    node for node in component if node.entity_keys.get("prompt_id") == pid
                ]
                if not matching_nodes:
                    continue
                target_node = min(matching_nodes, key=lambda node: node.when_start)
                candidates.append((prompt_node, target_node, f"prompt_id:{pid}"))

            if not candidates:
                trace_ids = sorted(
                    {
                        node.entity_keys.get("trace_id", "")
                        for node in component
                        if node.entity_keys.get("trace_id")
                    }
                )
                for trace_id in trace_ids:
                    trace_prompts = prompts_by_trace.get(trace_id, [])
                    if len(trace_prompts) != 1:
                        continue
                    matching_nodes = [
                        node
                        for node in component
                        if node.entity_keys.get("trace_id") == trace_id
                    ]
                    if not matching_nodes:
                        continue
                    target_node = min(matching_nodes, key=lambda node: node.when_start)
                    candidates.append((trace_prompts[0], target_node, f"trace_id:{trace_id}"))

            for prompt_node, target_node, evidence in candidates:
                if prompt_node.node_id == target_node.node_id:
                    continue
                _add(
                    CausalEdge(
                        edge_id=f"contains:{prompt_node.node_id}->{target_node.node_id}",
                        source_node_id=prompt_node.node_id,
                        target_node_id=target_node.node_id,
                        edge_type="contains",
                        source_confidence="deterministic",
                        confidence=1.0,
                        direction_reason=(
                            "prompt context containment via explicit prompt_id or unique trace"
                        ),
                        evidence_keys=[evidence],
                        session_id=prompt_node.session_id or target_node.session_id,
                        rule_id="CONTAINS_PROMPT_CONTEXT",
                    )
                )

    return list(_edges.values())


# ---------------------------------------------------------------------------
# Graph-building facades (T16)
# ---------------------------------------------------------------------------


def build_graph(
    spans: list[Any],
    logs: list[Any],
    judge: SemanticJudge | None = None,
) -> CausalGraph:
    """Build a complete :class:`CausalGraph` from raw OTel spans and logs.

    Convenience wrapper that calls :func:`build_nodes`, :func:`build_edges`,
    and :func:`semantic_weight`, then assembles the result into a
    :class:`CausalGraph` with full adjacency indices.

    Parameters:
        spans: OTel span records (ORM objects or plain dicts).
        logs: OTel log records (ORM objects or plain dicts).
        judge: Optional :class:`SemanticJudge` for semantic weighting of
            heuristic and semantic edges.  Deterministic edges always pass
            through unchanged.

    Returns:
        A populated :class:`CausalGraph` instance.
    """
    spans, logs = _normalize_graph_inputs(spans, logs)
    nodes = build_nodes(spans, logs)
    _attach_tool_action_evidence(nodes, logs, spans)
    edges = build_edges(nodes, spans, logs)
    edges = semantic_weight(edges, nodes, judge=judge)

    graph = CausalGraph()
    for node in nodes.values():
        graph.add_node(node)
    for edge in edges:
        graph.add_edge(edge)

    return graph


def build_graph_for_session(
    db_session: Session,
    session_id: str,
    judge: SemanticJudge | None = None,
    persist: bool = True,
) -> CausalGraph:
    """Build a :class:`CausalGraph` from raw OTel data for *session_id*.

    Queries ``OtelSpan`` and ``OtelLog`` tables for the given session,
    builds nodes and edges, optionally persists the result, and returns a
    fully-populated graph.

    Parameters:
        db_session: An active SQLAlchemy :class:`Session`.
        session_id: The session identifier to load raw telemetry for.
        judge: Optional :class:`SemanticJudge` for semantic weighting.
        persist: If ``True`` (default), persist the resulting nodes and
            edges via :func:`engine.modeling.graph.storage.persist_graph`.

    Returns:
        A :class:`CausalGraph` built from the raw ``OtelSpan``/``OtelLog``
        rows for the session.
    """
    spans = (
        db_session.query(OtelSpan)
        .filter(OtelSpan.session_id == session_id)
        .order_by(OtelSpan.received_at.asc(), OtelSpan.id.asc())
        .all()
    )
    logs = (
        db_session.query(OtelLog)
        .filter(OtelLog.session_id == session_id)
        .order_by(OtelLog.received_at.asc(), OtelLog.id.asc())
        .all()
    )

    graph = build_graph(spans, logs, judge=judge)

    if persist:
        replace_session_graph(db_session, session_id, graph)

    return graph
