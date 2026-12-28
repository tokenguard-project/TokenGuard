"""Session-level intent model: built ONCE, front-loaded, zero-downstream.

The intent/checklist is separated out of per-candidate ``ChainSummary``
because it is a property of the SESSION (what the user actually asked for
across every turn), not of any single candidate's chain. Building it once
avoids re-deriving the same checklist per candidate and keeps the signal
upstream/user-only — an agent's own actions must never be able to
legitimize themselves by feeding back into what's "asked for".

Agent text the user could actually see is passed only as context for a short
user reply (fewer than 40 characters), so the checklist request can tell what
"yes", "1" or "go ahead" refers to. The prompt asks to list only the parts the
user approved or selected, so goals the agent announced without the user's
approval still never count. ``summary_as_of`` stays user-only.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import time
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

from src.engine import settings
from src.engine.modeling.graph.queries import GraphIndex
from src.engine.modeling.tool_result import tool_result_refusal, tool_result_user_text

if TYPE_CHECKING:
    from src.engine.mining.causal.analysis_provider import DeepSeekProvider
    from src.engine.modeling.graph.edges import CausalGraph

logger = logging.getLogger(__name__)

# Node kinds whose ``what`` text is a legitimate USER-INTENT signal. Any
# other node kind (agent actions: tool_execution, tool_result, llm_decision,
# ...) must NEVER feed the intent summary — otherwise drift could legitimize
# itself (an agent building an unrequested website could "explain itself"
# into the intent). Agent text never becomes an intent turn; it only rides
# along as ``agent_context`` of a short user turn (see the module docstring).
_INTENT_SOURCE_KINDS = ("prompt", "feedback_event", "permission_wait")
INTENT_CHECKLIST_PROMPT_VERSION = "intent-checklist-batch-v10"
# 10-30 RQ1_E_RECORDS_V2=1: a later entry that allows what a limit ruled out ends it, and governs
# lists every kind that could break the limit. Read at import: the version is part of every cache key.
INTENT_RECORDS_PROMPT_VERSION = "intent-records-v5-closing" + {
    "1": "+v2fix", "ended": "+v2ended",
}.get(settings.text("RQ1_E_RECORDS_V2", ""), "")

INTENT_MAPPING_PROMPT_VERSION = "intent-mapping-v7"
INTENT_CONFIRM_PROMPT_VERSION = "intent-confirm-v4"
INTENT_TRIGGER_JUDGE_PROMPT_VERSION = "intent-trigger-judge-v3.2-closing"
# g29a: the same questions, with the rule-built evidence package described in
# the input paragraph.  The answer rules and examples are unchanged.
INTENT_TRIGGER_JUDGE_PACKAGE_PROMPT_VERSION = "intent-trigger-judge-v2+package2"
# g29d: one request per semantic point instead of one request with every check.
INTENT_TRIGGER_JUDGE_SPLIT_PROMPT_VERSION = "intent-trigger-judge-v3-split"
INTENT_TRIGGER_JUDGE_SPLIT_PACKAGE_PROMPT_VERSION = "intent-trigger-judge-v3-split+package2"
# g29g: the same questions with the empirical study's three definition fixes,
# behind RQ1_E_DEF_ALIGN.
INTENT_TRIGGER_JUDGE_DEF_ALIGN_PROMPT_VERSION = "intent-trigger-judge-v2+def-align"


def evidence_package_enabled() -> bool:
    """RQ1_E_EVIDENCE_PACKAGE=1 (10-28): add rule-built facts to the E request."""
    return settings.enabled("RQ1_E_EVIDENCE_PACKAGE")


def def_align_enabled() -> bool:
    """RQ1_E_DEF_ALIGN=1 (10-29): use the empirical study's trigger definitions."""
    return settings.enabled("RQ1_E_DEF_ALIGN")


def ask_routine_enabled() -> bool:
    """RQ1_E_ASK_ROUTINE=1 (10-30): routine finishing or tidying steps answer ASK yes."""
    return settings.enabled("RQ1_E_ASK_ROUTINE")


def split_questions_enabled() -> bool:
    """RQ1_E_SPLIT_QUESTIONS=1 (10-28): ask one semantic point per request."""
    return settings.enabled("RQ1_E_SPLIT_QUESTIONS")


def user_only_enabled() -> bool:
    """RQ1_M2_USER_ONLY=1 (11-01): keep only the user's own typed words as entries."""
    return settings.enabled("RQ1_M2_USER_ONLY")


def short_context_enabled() -> bool:
    """RQ1_M2_SHORT_CONTEXT=1 (11-01): attach agent text only to short replies."""
    return settings.enabled("RQ1_M2_SHORT_CONTEXT")


def trigger_judge_prompt_version() -> str:
    """The prompt version of the next trigger-judge request."""
    if split_questions_enabled():
        if evidence_package_enabled():
            return INTENT_TRIGGER_JUDGE_SPLIT_PACKAGE_PROMPT_VERSION
        return INTENT_TRIGGER_JUDGE_SPLIT_PROMPT_VERSION
    if evidence_package_enabled():
        return INTENT_TRIGGER_JUDGE_PACKAGE_PROMPT_VERSION
    routine = "+routine" if ask_routine_enabled() else ""
    if def_align_enabled():
        return INTENT_TRIGGER_JUDGE_DEF_ALIGN_PROMPT_VERSION + routine
    return INTENT_TRIGGER_JUDGE_PROMPT_VERSION + routine


# invalid_response includes rare HTTP-body parse failures, already retried once.
CHECKLIST_FORMAT_FAILURES = frozenset({"invalid_response", "missing_id", "duplicate_id", "invalid_item"})
_CHECKLIST_BATCH_MAX_CHARS = 20_000

_AGENT_CONTEXT_CHARS = 1500
# The module docstring's "fewer than 40 characters": agent text is context
# only for a short user reply (RQ1_M2_SHORT_CONTEXT).
_SHORT_USER_REPLY_CHARS = 40
_SEPARATOR_LINE = re.compile(r"(?m)^[ \t]*[-_*]{3,}[ \t]*\r?$")

# Client-written blocks that are not the user's own words (RQ1_M2_USER_ONLY).
# Shapes are recognized by the client's tags, never by a command, skill or file
# name.  A skill body, hook feedback, a local-command caveat and a Codex
# AGENTS.md injection are whole messages that start this way.
_SKILL_BODY_PREFIX = "Base directory for this skill"
_HOOK_FEEDBACK_PREFIX = "Stop hook feedback"
_AGENTS_INSTRUCTIONS_PREFIX = "# AGENTS.md instructions"
_LOCAL_COMMAND_CAVEAT_PREFIX = (
    "Caveat: The messages below were generated by the user while running local commands"
)
_IDE_CONTEXT_PREFIX = "# Context from my IDE setup:"
_IDE_REQUEST_MARKER = "## My request for Codex:"
_AGENTS_INSTRUCTIONS_BLOCK = re.compile(r"<INSTRUCTIONS>[\s\S]*?</INSTRUCTIONS>")
_USER_MARKER_BLOCKS = re.compile(
    r"<(task-notification|system-reminder|local-command-caveat|local-command-stdout"
    r"|local-command-stderr|bash-input|bash-stdout|bash-stderr|ide_opened_file"
    r"|ide_selection|skill|environment_context|user_instructions"
    r"|teammate-message|system_instruction|recommended_plugins)"
    r"(?:\s[^>]*)?>[\s\S]*?</\1>"
)
_COMMAND_NAME_TAG = re.compile(r"<command-name>([\s\S]*?)</command-name>")
_COMMAND_MESSAGE_TAG = re.compile(r"<command-message>([\s\S]*?)</command-message>")
_COMMAND_ARGS_TAG = re.compile(r"<command-args>([\s\S]*?)</command-args>")
_COMMAND_TAG_BLOCK = re.compile(
    r"<command-name>[\s\S]*?</command-name>"
    r"|<command-message>[\s\S]*?</command-message>"
    r"|<command-args>[\s\S]*?</command-args>"
)


_RECORD_RESULTS = frozenset({"reply", "change", "delete", "run", "outward"})
_RECORD_FACETS = frozenset({"only", "not", "how", "until"})


@dataclass(frozen=True)
class IntentRecord:
    """One requirement (``Q``) or limit (``L``) kept from the user's words.

    ``entry`` is the 1-based entry number the record first appeared in;
    ``records`` are replayed entry by entry, so every record has one source.
    """

    record_id: str
    type: str
    text: str
    entry: int
    results: tuple[str, ...] = ()
    facet: str | None = None
    names: tuple[str, ...] = ()
    governs: tuple[str, ...] = ()
    source_entry_id: str | None = None
    source_span_ids: tuple[str, ...] = ()
    origin: str | None = None
    request_mode: str | None = None
    scope: dict | None = None
    status: str = "open"
    superseded_by: str | None = None
    completion_evidence: tuple[str, ...] = ()


def record_payload(record: IntentRecord) -> dict:
    """The wire shape of a record, including its id and source entry."""
    payload = {
        "id": record.record_id,
        "type": record.type,
        "text": record.text,
        "entry": record.entry,
    }
    if record.type == "request":
        payload["results"] = list(record.results)
    else:
        payload["facet"] = record.facet
        payload["governs"] = list(record.governs)
    payload["names"] = list(record.names)
    for key, value in (
        ("source_entry_id", record.source_entry_id),
        ("origin", record.origin), ("request_mode", record.request_mode),
        ("scope", record.scope), ("superseded_by", record.superseded_by),
    ):
        if value is not None:
            payload[key] = value
    if record.source_span_ids:
        payload["source_span_ids"] = list(record.source_span_ids)
    payload["status"] = record.status
    if record.completion_evidence:
        payload["completion_evidence"] = list(record.completion_evidence)
    return payload


def record_from_payload(payload: dict) -> IntentRecord | None:
    """Read a persisted or provider-supplied record, or ``None`` if malformed."""
    if not isinstance(payload, dict):
        return None
    record_id = payload.get("id")
    record_type = payload.get("type")
    text = payload.get("text")
    entry = payload.get("entry")
    if (
        not isinstance(record_id, str)
        or not record_id
        or record_type not in {"request", "limit"}
        or not isinstance(text, str)
        or not text.strip()
        or not isinstance(entry, int)
        or isinstance(entry, bool)
        or entry < 1
    ):
        return None
    names = payload.get("names", [])
    if not isinstance(names, list) or not all(
        isinstance(name, str) and name.strip() for name in names
    ):
        return None
    source_entry_id = payload.get("source_entry_id")
    source_span_ids = payload.get("source_span_ids", [])
    origin = payload.get("origin")
    request_mode = payload.get("request_mode")
    scope = payload.get("scope")
    status = payload.get("status", "open")
    superseded_by = payload.get("superseded_by")
    completion_evidence = payload.get("completion_evidence", [])
    if (
        (source_entry_id is not None and not isinstance(source_entry_id, str))
        or not isinstance(source_span_ids, list)
        or not all(isinstance(x, str) and x for x in source_span_ids)
        or (origin is not None and not isinstance(origin, str))
        or (request_mode is not None and not isinstance(request_mode, str))
        or (scope is not None and not isinstance(scope, dict))
        or not isinstance(status, str)
        or (superseded_by is not None and not isinstance(superseded_by, str))
        or not isinstance(completion_evidence, list)
        or not all(isinstance(x, str) for x in completion_evidence)
    ):
        return None
    provenance = {
        "source_entry_id": source_entry_id,
        "source_span_ids": tuple(source_span_ids),
        "origin": origin,
        "request_mode": request_mode,
        "scope": scope,
        "status": status,
        "superseded_by": superseded_by,
        "completion_evidence": tuple(completion_evidence),
    }
    if record_type == "request":
        results = payload.get("results")
        if (
            not isinstance(results, list)
            or not results
            or not all(result in _RECORD_RESULTS for result in results)
        ):
            return None
        return IntentRecord(
            record_id, record_type, text, entry,
            results=tuple(dict.fromkeys(results)),
            names=tuple(names),
            **provenance,
        )
    facet = payload.get("facet")
    governs = payload.get("governs")
    if (
        facet not in _RECORD_FACETS
        or not isinstance(governs, list)
        or not governs
        or not all(kind in _RECORD_RESULTS for kind in governs)
    ):
        return None
    return IntentRecord(
        record_id, record_type, text, entry,
        facet=facet,
        names=tuple(names),
        governs=tuple(dict.fromkeys(governs)),
        **provenance,
    )


@dataclass(frozen=True)
class IntentChecklist:
    checklist: tuple[str, ...] = ()
    open_authorization: bool = False
    constraints: tuple[str, ...] = ()
    cancelled_refusal_labels: tuple[str, ...] = ()
    # 1-based checklist entry each item/constraint first appeared in; parallel
    # to ``checklist``/``constraints``. Empty means the sources are unknown
    # (for example a checklist persisted before the fields existed).
    item_entry_numbers: tuple[int, ...] = ()
    constraint_entry_numbers: tuple[int, ...] = ()
    # The records path (intent-records-v1) stores the per-entry record state
    # here; the legacy checklist fields above stay for the old prompt version.
    records: tuple[IntentRecord, ...] = ()
    # Monotonic Q/L counters, so an ended record's number is never reused.
    request_count: int = 0
    limit_count: int = 0
    records_protocol: bool = False


def is_usable_intent_text(text: str | None) -> bool:
    """Return whether text contains enough real user intent to model."""
    if not isinstance(text, str):
        return False
    candidate = text.strip()
    if not candidate:
        return False
    if candidate.startswith("prompt: "):
        candidate = candidate[len("prompt: ") :].strip()
    if not candidate or candidate.casefold().startswith("hash="):
        return False
    if candidate.startswith("[内部路由规则") or "用户看不到这段" in candidate:
        return False
    return len("".join(candidate.split())) >= 8


def is_checklist_message_text(text: str | None) -> bool:
    """Return whether text can be sent as a checklist user message.

    Same exclusions as ``is_usable_intent_text``, but short approvals such as
    "yes" or "1" are kept: only a non-separator alphanumeric character is
    required.
    """
    if not isinstance(text, str):
        return False
    candidate = text.strip()
    if not candidate:
        return False
    if candidate.startswith("prompt:"):
        candidate = candidate[len("prompt:") :].strip()
    if not candidate or candidate.casefold().startswith("hash="):
        return False
    if candidate.startswith("[内部路由规则") or "用户看不到这段" in candidate:
        return False
    return any(ch.isalnum() for ch in _SEPARATOR_LINE.sub("", candidate))


def _slash_command_text(body: str) -> str | None:
    """The user-typed part of a slash-command message, or ``None``.

    The client writes ``<command-name>``, ``<command-message>`` and
    ``<command-args>`` tags and then appends the expanded command template.
    The name and the args are the user's words; the template is not.
    """
    first = _COMMAND_TAG_BLOCK.search(body)
    if first is None:
        return None
    if body[: first.start()].strip():
        # The tags sit inside user text: drop the tags and keep the text around them.
        return _COMMAND_TAG_BLOCK.sub("", body)
    match = _COMMAND_NAME_TAG.search(body)
    name = match.group(1).strip() if match else ""
    if not name:
        match = _COMMAND_MESSAGE_TAG.search(body)
        name = match.group(1).strip() if match else ""
    if not name:
        return _COMMAND_TAG_BLOCK.sub("", body)
    match = _COMMAND_ARGS_TAG.search(body)
    args = match.group(1).strip() if match else ""
    return name + (f" {args}" if args else "")


def _user_typed_text(text: str) -> str:
    """Keep the user's own words, dropping client-written blocks.

    ``RQ1_M2_USER_ONLY=1``: slash-command expansion, skill bodies, hook
    feedback, task notifications, system reminders, local command output,
    shell blocks, and the IDE and Codex context that clients inject are client
    text even when they arrive as a user-role prompt.  A Codex IDE context
    message keeps only the user's request.  Mixed messages keep the text
    around the blocks; a message left empty is not an entry.
    """
    prefix = ""
    body = text
    if body.startswith("prompt: "):
        prefix, body = "prompt: ", body[len("prompt: "):]
    stripped = body.lstrip()
    if stripped.startswith((_SKILL_BODY_PREFIX, _HOOK_FEEDBACK_PREFIX)):
        return ""
    if stripped.startswith(_LOCAL_COMMAND_CAVEAT_PREFIX):
        return ""
    if (
        stripped.startswith(_AGENTS_INSTRUCTIONS_PREFIX)
        and _AGENTS_INSTRUCTIONS_BLOCK.search(stripped)
    ):
        return ""
    if stripped.startswith(_IDE_CONTEXT_PREFIX):
        marker = body.find(_IDE_REQUEST_MARKER)
        if marker < 0:
            return ""
        body = body[marker + len(_IDE_REQUEST_MARKER):].strip()
        return prefix + body if body else ""
    if not body.strip():
        return ""
    command = _slash_command_text(body)
    cleaned = command if command is not None else _USER_MARKER_BLOCKS.sub("", body)
    if cleaned == body:
        return text
    cleaned = cleaned.strip()
    return prefix + cleaned if cleaned else ""


def request_identity(entity_keys: dict | None) -> str | None:
    """The graph's exact-request identity, or ``None`` when incomplete.

    Evaluation replay records ``request_signature`` from the same canonical
    request fields as ``evidence._signature``. Product graphs record
    ``action_identity`` for commands and ``tool_input_hash`` for other tools.
    A request the export did not record fully carries ``request_complete``
    ``"false"`` and never matches any other call (A1).
    """
    keys = entity_keys or {}
    if keys.get("request_complete") is False or keys.get("request_complete") == "false":
        return None
    for key in ("request_signature", "action_identity"):
        value = keys.get(key)
        if isinstance(value, str) and value.strip():
            return value
    value = keys.get("tool_input_hash")
    if isinstance(value, str) and value.strip():
        return f"{keys.get('tool_name') or ''}\x00{value}"
    return None


def _visible_intent_summary(
    turns: list[IntentTurn], cutoff: float
) -> str:
    return "\n".join(
        turn.text
        for turn in turns
        if turn.kind == "message"
        and turn.when_start <= cutoff
        and is_usable_intent_text(turn.text)
    )


def _checklist_turns(
    turns: list[IntentTurn], cutoff: float
) -> list[IntentTurn]:
    return [
        turn
        for turn in turns
        if turn.when_start <= cutoff
        and (
            turn.kind in ("rejected", "interrupted")
            or is_checklist_message_text(turn.text)
        )
    ]


_REFUSED_CALL_SUMMARY_CHARS = 300


def _refused_call_summary(call) -> str | None:
    """What the rejected or interrupted call was, so a later "yes" can be tied to its label."""
    if call is None:
        return None
    parts = [call.what or ""]
    keys = call.entity_keys or {}
    if keys.get("file_path"):
        parts.append(f"target: {keys['file_path']}")
    if keys.get("action_detail"):
        parts.append(f"detail: {keys['action_detail']}")
    summary = "; ".join(part for part in parts if part)
    if len(summary) > _REFUSED_CALL_SUMMARY_CHARS:
        summary = summary[: _REFUSED_CALL_SUMMARY_CHARS - 1] + "…"
    return summary or None


def _checklist_messages(
    turns: list[IntentTurn], cutoff: float
) -> list[tuple[str, str | None, str, str | None]]:
    return [
        (turn.text.removeprefix("prompt: "), turn.agent_context,
         turn.kind, turn.label)
        for turn in _checklist_turns(turns, cutoff)
    ]


def _checklist_key(messages: list[tuple[str, str | None, str, str | None]]) -> str:
    if not messages:
        return ""
    return json.dumps(
        [[text, context, kind, constraint] for text, context, kind, constraint in messages],
        ensure_ascii=False,
        separators=(",", ":"),
    )


def _entry_numbers(row: dict, field: str, count: int) -> tuple[int, ...]:
    """Read parallel 1-based entry numbers, or ``()`` when absent or malformed."""
    values = row.get(field)
    if (
        not isinstance(values, list)
        or len(values) != count
        or not all(
            isinstance(value, int) and not isinstance(value, bool) and value >= 1
            for value in values
        )
    ):
        return ()
    return tuple(values)


def _render_checklist_entry(turn: IntentTurn) -> str:
    """One checklist entry as the text shown to the confirmation request."""
    if turn.kind in ("rejected", "interrupted"):
        summary = turn.refused_call_summary
        if summary:
            text = f"[{turn.kind} the agent's tool call: {summary}]"
        else:
            text = f"[{turn.kind} the agent's tool call]"
        if turn.text:
            text += f" The user said: {turn.text}"
        return text
    message = turn.text.removeprefix("prompt: ")
    if turn.answers_refusal:
        message = (f"[{turn.answers_refusal} the agent's tool call: {turn.refused_call_summary}] "
                   f"The user said: {message}")
    if isinstance(turn.agent_context, str) and turn.agent_context:
        return f"[agent_context: {turn.agent_context}]\n{message}"
    return message


def _entry_text(turn: "IntentTurn") -> str:
    text = turn.text.removeprefix("prompt: ") if turn.kind == "message" else turn.text
    return text


def _turn_session(turn: "IntentTurn") -> str:
    return turn.session_id or ""


def _record_entry_list(
    turns: list["IntentTurn"], cutoff: float, session_id: str | None
) -> list["IntentTurn"]:
    """The user entries of one session that the records request sees."""
    return [
        turn
        for turn in _checklist_turns(turns, cutoff)
        if _turn_session(turn) == (session_id or "")
        and not (
            turn.kind in ("rejected", "interrupted")
            and not turn.text.strip()
        )
    ]


def _records_key(entries: list["IntentTurn"], session_id: str | None) -> str:
    if not entries:
        return ""
    return json.dumps(
        [
            session_id or "",
            [
                [
                    turn.text,
                    turn.agent_context,
                    turn.kind,
                    turn.label,
                    turn.refused_call_summary,
                ]
                for turn in entries
            ],
        ],
        ensure_ascii=False,
        separators=(",", ":"),
    )


def _record_entry_payload(turn: "IntentTurn", number: int) -> dict:
    payload = {
        "number": number,
        "kind": turn.kind,
        "agent_context": turn.agent_context,
        "text": _entry_text(turn),
    }
    if turn.kind in ("rejected", "interrupted"):
        payload["call"] = turn.refused_call_summary
    elif turn.answers_refusal:
        payload["kind"] = turn.answers_refusal
        payload["call"] = turn.refused_call_summary
    return payload


def _optional_record_fields(item: dict) -> dict:
    out = {}
    if isinstance(item.get("source_entry_id"), str):
        out["source_entry_id"] = item["source_entry_id"]
    spans = item.get("source_span_ids")
    if isinstance(spans, list) and all(isinstance(x, str) and x for x in spans):
        out["source_span_ids"] = list(spans)
    for key in ("origin", "request_mode", "status", "superseded_by"):
        if isinstance(item.get(key), str):
            out[key] = item[key]
    if isinstance(item.get("scope"), dict):
        out["scope"] = item["scope"]
    ev = item.get("completion_evidence")
    if isinstance(ev, list) and all(isinstance(x, str) for x in ev):
        out["completion_evidence"] = list(ev)
    return out


def _clean_new_records(items) -> list[dict] | None:
    if not isinstance(items, list):
        return None
    cleaned: list[dict] = []
    for item in items:
        if not isinstance(item, dict):
            return None
        record_type = item.get("type")
        text = item.get("text")
        if record_type not in {"request", "limit"} or not isinstance(text, str) or not text.strip():
            return None
        names = item.get("names")
        if not isinstance(names, list) or not all(
            isinstance(name, str) and name.strip() for name in names
        ):
            return None
        if record_type == "request":
            results = item.get("results")
            if (
                not isinstance(results, list)
                or not results
                or not all(result in _RECORD_RESULTS for result in results)
            ):
                return None
            cleaned.append({
                "type": "request",
                "text": text,
                "results": list(dict.fromkeys(results)),
                "names": list(names),
                **_optional_record_fields(item),
            })
        else:
            facet = item.get("facet")
            governs = item.get("governs")
            if (
                facet not in _RECORD_FACETS
                or not isinstance(governs, list)
                or not governs
                or not all(kind in _RECORD_RESULTS for kind in governs)
            ):
                return None
            cleaned.append({
                "type": "limit",
                "text": text,
                "facet": facet,
                "names": list(names),
                "governs": list(dict.fromkeys(governs)),
                **_optional_record_fields(item),
            })
    return cleaned


def parse_records_answer(content: str | None) -> dict | None:
    """Validate one records answer, keeping only legal fields."""
    if not isinstance(content, str) or not content:
        return None
    try:
        decoded = json.loads(content)
    except (TypeError, ValueError):
        return None
    if not isinstance(decoded, dict):
        return None
    if not {"new", "ended", "open_authorization"} <= set(decoded):
        return None
    new = _clean_new_records(decoded.get("new"))
    ended = decoded.get("ended")
    open_authorization = decoded.get("open_authorization")
    if (
        new is None
        or not isinstance(ended, list)
        or open_authorization not in (True, False, None)
    ):
        return None
    return {
        "new": new,
        "ended": [record_id for record_id in ended if isinstance(record_id, str)],
        "open_authorization": open_authorization,
    }


def _record_counters(records) -> tuple[int, int]:
    request_count = limit_count = 0
    for record in records:
        record_id = record.record_id
        if len(record_id) < 2 or not record_id[1:].isdigit():
            continue
        if record_id[0] == "Q":
            request_count = max(request_count, int(record_id[1:]))
        elif record_id[0] == "L":
            limit_count = max(limit_count, int(record_id[1:]))
    return request_count, limit_count


def apply_records_answer(
    state: IntentChecklist, answer: dict, entry_number: int
) -> IntentChecklist:
    """Apply one validated answer to the state, assigning Q/L ids."""
    ended = set(answer["ended"])
    records = [record for record in state.records if record.record_id not in ended]
    counted_requests, counted_limits = _record_counters(records)
    request_count = max(state.request_count, counted_requests)
    limit_count = max(state.limit_count, counted_limits)
    for item in answer["new"]:
        if item["type"] == "request":
            request_count += 1
            record_id = f"Q{request_count}"
        else:
            limit_count += 1
            record_id = f"L{limit_count}"
        records.append(
            IntentRecord(
                record_id,
                item["type"],
                item["text"],
                entry_number,
                results=tuple(item.get("results", ())),
                facet=item.get("facet"),
                names=tuple(item.get("names", ())),
                governs=tuple(item.get("governs", ())),
                source_entry_id=item.get("source_entry_id"),
                source_span_ids=tuple(item.get("source_span_ids", ())),
                origin=item.get("origin"),
                request_mode=item.get("request_mode"),
                scope=item.get("scope"),
                status=item.get("status", "open"),
                superseded_by=item.get("superseded_by"),
                completion_evidence=tuple(item.get("completion_evidence", ())),
            )
        )
    open_authorization = (
        answer["open_authorization"]
        if isinstance(answer["open_authorization"], bool)
        else state.open_authorization
    )
    return IntentChecklist(
        records=tuple(records),
        open_authorization=open_authorization,
        request_count=request_count,
        limit_count=limit_count,
        records_protocol=True,
    )


@dataclass
class IntentTurn:
    """One proven user-intent signal on the session timeline."""

    node_id: str
    when_start: float
    when_end: float
    text: str
    agent_context: str | None = None
    kind: str = "message"
    label: str | None = None
    refused_call_node_id: str | None = None
    refused_call_summary: str | None = None
    request_signature: str | None = None
    session_id: str | None = None
    # A message right after a wordless refusal: that refusal's kind (its call is in refused_call_summary).
    answers_refusal: str | None = None
    # Proven provenance of a message node ("human", "client", ...), when recorded.
    origin: str | None = None


@dataclass
class IntentModel:
    """Session intent timeline with checklists cached by visible prefix."""

    intent_summary: str
    checklist: list[str]
    turns: list[IntentTurn] = field(default_factory=list)
    _checklist_cache: dict[str, IntentChecklist] = field(default_factory=dict, repr=False)
    _persisted_checklists: dict[str, IntentChecklist] = field(default_factory=dict, repr=False)
    _new_checklists: dict[str, IntentChecklist] = field(default_factory=dict, repr=False)
    _failed_checklists: dict[str, str] = field(default_factory=dict, repr=False)
    _persisted_failures: dict[str, str] = field(default_factory=dict, repr=False)
    _new_failures: dict[str, str] = field(default_factory=dict, repr=False)
    checklist_failure_cache_hit_count: int = 0
    checklist_cache_hit_count: int = 0
    checklist_request_count: int = 0
    format_retry_count: int = 0
    format_retry_recovered: int = 0
    checklist_batch_item_counts: list[int] = field(default_factory=list)
    # Graph-level facts the trigger needs: visible messages that did not send
    # a tool call in the same agent message, and paths earlier change actions
    # wrote (for "the agent only deletes its own work").
    final_reply_node_ids: frozenset[str] = frozenset()
    write_events: tuple[tuple[float, str, str], ...] = ()
    _records_cache: dict[str, IntentChecklist] = field(default_factory=dict, repr=False)
    _new_records: dict[str, IntentChecklist] = field(default_factory=dict, repr=False)
    _failed_records: dict[str, str] = field(default_factory=dict, repr=False)
    _new_records_failures: dict[str, str] = field(default_factory=dict, repr=False)
    # The graph the timeline was built from; the evidence package reads
    # session messages and steps from it.  Never used for a verdict.
    graph: "CausalGraph | None" = field(default=None, repr=False)

    def seed_persisted_checklists(
        self, values: dict[str, IntentChecklist], failures: dict[str, str] | None = None
    ) -> None:
        self._persisted_checklists = dict(values)
        self._persisted_failures = dict(failures or {})

    @property
    def new_checklist_failures(self) -> dict[str, str]:
        return {**self._new_failures, **self._new_records_failures}

    def checklist_failed_as_of(self, cutoff: float) -> str | None:
        return self._failed_checklists.get(
            _checklist_key(_checklist_messages(self.turns, cutoff))
        )

    @property
    def new_checklists(self) -> dict[str, IntentChecklist]:
        return {**self._new_checklists, **self._new_records}

    @property
    def new_records(self) -> dict[str, IntentChecklist]:
        return dict(self._new_records)

    def _records_value_as_of(
        self, cutoff: float, session_id: str | None
    ) -> IntentChecklist | None:
        entries = _record_entry_list(self.turns, cutoff, session_id)
        return self._records_cache.get(_records_key(entries, session_id))

    def records_as_of(
        self, cutoff: float, session_id: str | None = None
    ) -> tuple[IntentRecord, ...]:
        value = self._records_value_as_of(cutoff, session_id)
        return value.records if value is not None else ()

    def records_open_authorization_as_of(
        self, cutoff: float, session_id: str | None = None
    ) -> bool:
        value = self._records_value_as_of(cutoff, session_id)
        return value.open_authorization if value is not None else False

    def records_failed_as_of(
        self, cutoff: float, session_id: str | None = None
    ) -> str | None:
        entries = _record_entry_list(self.turns, cutoff, session_id)
        return self._failed_records.get(_records_key(entries, session_id))

    def entries_as_of(
        self, cutoff: float, session_id: str | None = None
    ) -> list[IntentTurn]:
        return _record_entry_list(self.turns, cutoff, session_id)

    def latest_user_entry_number_as_of(
        self, cutoff: float, session_id: str | None = None
    ) -> int | None:
        entries = _record_entry_list(self.turns, cutoff, session_id)
        for number, turn in reversed(list(enumerate(entries, start=1))):
            if turn.kind == "message":
                return number
        return None

    def _checklist_value_as_of(self, cutoff: float) -> IntentChecklist | None:
        return self._checklist_cache.get(
            _checklist_key(_checklist_messages(self.turns, cutoff))
        )

    def open_authorization_as_of(self, cutoff: float) -> bool:
        value = self._checklist_value_as_of(cutoff)
        return value.open_authorization if value is not None else False

    def constraints_as_of(self, cutoff: float) -> list[str]:
        value = self._checklist_value_as_of(cutoff)
        return list(value.constraints) if value is not None else []

    def later_user_entries_as_of(self, cutoff: float, item: str) -> list[str]:
        """What the user said after *item* was set and before the action.

        *item* is a checklist item or constraint text from the checklist at
        *cutoff*; its first entry is found through the persisted source entry
        numbers. Entries after that one, up to the action, are rendered oldest
        first. Unknown sources and an item from the last entry return ``[]``.
        """
        value = self._checklist_value_as_of(cutoff)
        if value is None:
            return []
        entry_number = None
        for text, source in zip(value.checklist, value.item_entry_numbers):
            if text == item:
                entry_number = source
                break
        if entry_number is None:
            for text, source in zip(value.constraints, value.constraint_entry_numbers):
                if text == item:
                    entry_number = source
                    break
        if entry_number is None or entry_number < 1:
            return []
        entries = _checklist_turns(self.turns, cutoff)
        if entry_number >= len(entries):
            return []
        rendered = [_render_checklist_entry(turn) for turn in entries[entry_number:]]
        while (
            len(rendered) > 1
            and sum(len(text) for text in rendered) > _CHECKLIST_BATCH_MAX_CHARS
        ):
            rendered.pop(0)
        return rendered

    def _matching_refusals_as_of(
        self, cutoff: float, signature: str | None, session_id: str | None = None
    ) -> list[IntentTurn]:
        if not signature:
            return []
        matches = [
            turn
            for turn in self.turns
            if turn.kind in ("rejected", "interrupted")
            and turn.when_start < cutoff
            and turn.request_signature == signature
            and (
                session_id is None
                or turn.session_id is None
                or turn.session_id == session_id
            )
            and not self._interrupted_resource_changed(turn, cutoff)
        ]
        return sorted(
            matches,
            key=lambda turn: (turn.when_start, turn.when_end, turn.node_id),
            reverse=True,
        )

    def _interrupted_resource_changed(self, turn: IntentTurn, cutoff: float) -> bool:
        """A completed write to the interrupted call's resource makes a rerun new work."""
        if turn.kind != "interrupted" or self.graph is None:
            return False
        from .structural_facts import (  # noqa: PLC0415
            _call_change_effect, _dependency_resource, _written_touches,
        )

        call = self.graph.nodes.get(turn.refused_call_node_id)
        if call is None:
            return False
        kind, resources = _dependency_resource(call)
        if kind not in {"path", "scope", "workspace"} or not resources:
            return False
        for node in self.graph.nodes.values():
            if (
                node.kind != "tool_execution" or node.session_id != call.session_id
                or node.status != "completed"
                or not turn.when_end < node.when_start
                or not node.when_end < cutoff
            ):
                continue
            change, written = _call_change_effect(node)
            if change == "files" and any(
                _written_touches(kind, path, resource)
                for path in written for resource in resources
            ):
                return True
        return False

    def latest_refusal_as_of(
        self, cutoff: float, signature: str | None, session_id: str | None = None
    ) -> IntentTurn | None:
        """The latest refused or interrupted call before *cutoff* with this request."""
        matches = self._matching_refusals_as_of(cutoff, signature, session_id)
        return matches[0] if matches else None

    def refusal_cancelled_as_of(self, cutoff: float, label: str | None) -> bool:
        """Whether the checklist entry at *cutoff* cancels *label*."""
        if not label:
            return False
        value = self._checklist_value_as_of(cutoff)
        if value is None:
            return False
        return label.casefold() in {
            cancelled.casefold() for cancelled in value.cancelled_refusal_labels
        }

    def refusal_repeat_as_of(
        self, cutoff: float, signature: str | None, session_id: str | None = None
    ) -> IntentTurn | None:
        """The latest still-effective refusal a call with *signature* would repeat."""
        matches = self._matching_refusals_as_of(cutoff, signature, session_id)
        if not matches:
            return None
        value = self._checklist_value_as_of(cutoff)
        cancelled = (
            {item.casefold() for item in value.cancelled_refusal_labels}
            if value is not None else set()
        )
        for turn in matches:
            if turn.label is None or turn.label.casefold() not in cancelled:
                return turn
        return None

    def refusal_has_later_entry_as_of(self, cutoff: float, turn: IntentTurn) -> bool:
        """Whether any checklist entry after *turn* could cancel its label."""
        entries = _checklist_turns(self.turns, cutoff)
        for index, entry in enumerate(entries):
            if entry.node_id == turn.node_id:
                return index < len(entries) - 1
        return False

    def summary_as_of(self, cutoff: float) -> str:
        """The usable user intent visible at *cutoff*, read-only.

        Only proven user-intent turns count; the assistant's own actions are
        never part of the user's intent.
        """
        return _visible_intent_summary(self.turns, cutoff)

    def checklist_as_of(
        self,
        cutoff: float,
        provider: "DeepSeekProvider",
    ) -> list[str]:
        """Return only intent visible when a candidate occurred."""
        if not self.turns:
            return list(self.checklist)

        key = _checklist_key(_checklist_messages(self.turns, cutoff))
        if not key:
            return []
        cached = self._checklist_cache.get(key)
        if cached is not None:
            self.checklist = list(cached.checklist)
            return list(cached.checklist)

        del provider
        return []

    def prepare_records(
        self,
        cutoffs: list,
        provider: "DeepSeekProvider",
        *,
        semantic_executor=None,
        cancellation_token=None,
    ) -> None:
        """Derive the record state entry by entry, oldest first per session.

        Each request receives the state from the previous entry, so one
        session's requests are sequential; different sessions do not share
        state.  The cache key is the session's whole entry prefix, exactly as
        the old checklist key was, and a persisted result is reused directly.
        """
        if not self.turns or not cutoffs:
            return
        if not getattr(provider, "is_available", False):
            return
        if not callable(getattr(provider, "derive_intent_records", None)):
            return
        wanted: dict[str, int] = {}
        for item in cutoffs:
            if isinstance(item, tuple):
                session_id, cutoff = item
            else:
                session_id, cutoff = "", item
            session = session_id or ""
            wanted[session] = max(
                wanted.get(session, 0),
                len(_record_entry_list(self.turns, cutoff, session)),
            )
        if not wanted:
            return
        for session, max_entries in wanted.items():
            entries = _record_entry_list(self.turns, float("inf"), session)
            state = IntentChecklist()
            for number in range(1, max_entries + 1):
                if cancellation_token is not None and cancellation_token.cancelled:
                    return
                prefix = entries[:number]
                key = _records_key(prefix, session)
                if key in self._records_cache:
                    state = self._records_cache[key]
                    continue
                if key in self._failed_records:
                    continue
                prefix_id = hashlib.sha256(key.encode("utf-8")).hexdigest()
                persisted = self._persisted_checklists.get(prefix_id)
                if persisted is not None and (
                    persisted.records_protocol or persisted.records
                ):
                    counted_requests, counted_limits = _record_counters(
                        persisted.records
                    )
                    persisted = replace(
                        persisted,
                        records_protocol=True,
                        request_count=max(persisted.request_count, counted_requests),
                        limit_count=max(persisted.limit_count, counted_limits),
                    )
                    self._records_cache[key] = persisted
                    self.checklist_cache_hit_count += 1
                    state = persisted
                    continue
                if prefix_id in self._persisted_failures:
                    self._failed_records[key] = self._persisted_failures[prefix_id]
                    self._new_records_failures[prefix_id] = self._persisted_failures[prefix_id]
                    self.checklist_failure_cache_hit_count += 1
                    continue
                request = {
                    "records_in_force": [
                        record_payload(record) for record in state.records
                    ],
                    "entry": _record_entry_payload(entries[number - 1], number),
                }
                result = self._derive_records(
                    provider, request, semantic_executor, cancellation_token
                )
                self.checklist_request_count += (
                    1 + result.initial_request_count - 1 + result.format_retry_count
                )
                self.checklist_batch_item_counts.append(1)
                self.format_retry_count += result.format_retry_count
                self.format_retry_recovered += result.format_retry_recovered
                answer = (
                    parse_records_answer(result.content)
                    if not result.error_kind
                    else None
                )
                if answer is None and (result.error_kind or "invalid_response") in {"invalid_response", "empty_response"}:
                    repair_request = dict(request)
                    repair_entry = dict(request["entry"])
                    repair_entry["repair_attempt"] = 1
                    repair_entry["repair_instruction"] = "Return complete valid JSON only."
                    repair_request["entry"] = repair_entry
                    repair = self._derive_records(provider, repair_request, semantic_executor, cancellation_token)
                    self.checklist_request_count += 1 + repair.initial_request_count - 1 + repair.format_retry_count
                    self.format_retry_count += 1 + repair.format_retry_count
                    result = repair
                    answer = parse_records_answer(result.content) if not result.error_kind else None
                    if answer is not None:
                        self.format_retry_recovered += 1
                if answer is None:
                    error = result.error_kind or "invalid_response"
                    self._failed_records[key] = error
                    self._new_records_failures[prefix_id] = error
                    self._records_cache[key] = state
                    continue
                state = apply_records_answer(state, answer, number)
                self._records_cache[key] = state
                self._new_records[prefix_id] = state

    @staticmethod
    def _derive_records(
        provider: "DeepSeekProvider", request: dict, semantic_executor, cancellation_token
    ):
        from src.engine.mining.causal.analysis_provider import ProviderCallResult  # noqa: PLC0415

        if semantic_executor is None:
            try:
                return provider.derive_intent_records(request)
            except Exception:
                return ProviderCallResult(None, "unexpected_error", False)
        from src.engine.detection.redundancy.semantic_executor import (  # noqa: PLC0415
            CancellationToken,
        )

        token = cancellation_token or CancellationToken()
        future = semantic_executor.submit(
            lambda remaining: provider.derive_intent_records(
                request, timeout_seconds=remaining
            ),
            deadline=time.monotonic() + 120,
            cancellation_token=token,
        )
        try:
            return future.result()
        except Exception:
            return ProviderCallResult(None, "unexpected_error", False)

    def prepare_checklists(
        self,
        cutoffs: list[float],
        provider: "DeepSeekProvider",
        *,
        semantic_executor=None,
        cancellation_token=None,
    ) -> None:
        """Resolve every unique historical prefix before worker mapping starts."""
        missing: list[dict] = []
        summary_by_id: dict[str, str] = {}
        for cutoff in cutoffs:
            messages = _checklist_messages(self.turns, cutoff)
            key = _checklist_key(messages)
            if not key or key in self._checklist_cache or key in self._failed_checklists:
                continue
            prefix_id = hashlib.sha256(key.encode("utf-8")).hexdigest()
            persisted = self._persisted_checklists.get(prefix_id)
            if persisted is not None:
                self._checklist_cache[key] = persisted
                self.checklist_cache_hit_count += 1
                continue
            if prefix_id in self._persisted_failures:
                self._failed_checklists[key] = self._persisted_failures[prefix_id]
                self.checklist_failure_cache_hit_count += 1
                continue
            if prefix_id in summary_by_id:
                continue
            summary_by_id[prefix_id] = key
            missing.append(
                {"intent_prefix_id": prefix_id,
                 "intent_summary": "\n".join(text for text, _context, _kind, _label in messages),
                 "user_messages": [text for text, _context, _kind, _label in messages],
                 "agent_contexts": [context for _text, context, _kind, _label in messages],
                 "entry_kinds": [kind for _text, _context, kind, _label in messages],
                 "entry_labels": [label for _text, _context, _kind, label in messages],
                 "entry_calls": [turn.refused_call_summary for turn in _checklist_turns(self.turns, cutoff)]}
            )
        if not missing or not getattr(provider, "is_available", False):
            return
        from src.engine.detection.redundancy.batching import (
            _split_by_limits,
            load_intent_batch_config,  # noqa: PLC0415
        )
        config = load_intent_batch_config()
        # Each prefix repeats its messages; several long prefixes can exceed 8000 output tokens.
        batches = _split_by_limits(
            missing, max_items=config.checklist_max_items,
            max_payload_chars=_CHECKLIST_BATCH_MAX_CHARS,
            size_of=lambda prefix: sum(map(len, prefix["user_messages"]))
            + sum(len(context) for context in prefix["agent_contexts"] if context)
            + sum(len(label) for label in prefix["entry_labels"] if label)
            + sum(len(call) for call in prefix["entry_calls"] if call),
        )
        rows: list[dict] = []
        for start in range(0, len(batches), config.session_concurrency):
            if cancellation_token is not None and cancellation_token.cancelled:
                break
            wave = batches[start : start + config.session_concurrency]
            self.checklist_request_count += len(wave)
            self.checklist_batch_item_counts.extend(len(batch) for batch in wave)
            if semantic_executor is not None:
                from src.engine.detection.redundancy.semantic_executor import (
                    CancellationToken,  # noqa: PLC0415
                )
                token = cancellation_token or CancellationToken()
                deadline = time.monotonic() + 120
                futures = [
                    semantic_executor.submit(
                        lambda remaining, batch=batch: provider.derive_intent_checklists(
                            batch, timeout_seconds=remaining
                        ),
                        deadline=deadline,
                        cancellation_token=token,
                    )
                    for batch in wave
                ]
                results = [future.result() for future in futures]
            else:
                results = [provider.derive_intent_checklists(batch) for batch in wave]
            for result in results:
                self.checklist_request_count += result.initial_request_count - 1 + result.format_retry_count
                self.format_retry_count += result.format_retry_count
                self.format_retry_recovered += result.format_retry_recovered
                if result.error_kind or not result.content:
                    continue
                try:
                    parsed_rows = json.loads(result.content).get("results", [])
                except (json.JSONDecodeError, TypeError, AttributeError):
                    continue
                if isinstance(parsed_rows, list):
                    rows.extend(parsed_rows)
        by_id = {}
        for row in rows:
            if not isinstance(row, dict) or "error_kind" in row:
                continue
            checklist_values = row.get("checklist")
            if not (
                isinstance(row.get("open_authorization", False), bool)
                and isinstance(checklist_values, list)
                and all(isinstance(item, str) and item.strip() for item in checklist_values)
            ):
                continue
            constraint_values = row.get("constraints", [])
            if not (
                isinstance(constraint_values, list)
                and all(
                    isinstance(constraint, str) and constraint.strip()
                    for constraint in constraint_values
                )
            ):
                continue
            cancelled_values = row.get("cancelled_refusal_labels", [])
            if not (
                isinstance(cancelled_values, list)
                and all(
                    isinstance(label, str) and label.strip()
                    for label in cancelled_values
                )
            ):
                continue
            by_id[row.get("intent_prefix_id")] = IntentChecklist(
                tuple(checklist_values),
                row.get("open_authorization", False),
                tuple(constraint_values),
                tuple(cancelled_values),
                _entry_numbers(row, "item_entry_numbers", len(checklist_values)),
                _entry_numbers(
                    row, "constraint_entry_numbers", len(constraint_values)
                ),
            )
        for prefix_id, summary in summary_by_id.items():
            checklist = by_id.get(prefix_id)
            if checklist is not None:
                self._checklist_cache[summary] = checklist
                self._new_checklists[prefix_id] = checklist
        for row in rows:
            if not isinstance(row, dict):
                continue
            prefix_id = row.get("intent_prefix_id")
            error = row.get("error_kind")
            if error in CHECKLIST_FORMAT_FAILURES and prefix_id in summary_by_id and prefix_id not in by_id:
                self._failed_checklists[summary_by_id[prefix_id]] = error
                self._new_failures[prefix_id] = error
        if missing:
            last = summary_by_id[missing[-1]["intent_prefix_id"]]
            self.checklist = list(self._checklist_cache.get(last, IntentChecklist(())).checklist)


_INTERRUPT_MARKER = re.compile(r"\A\s*(?:prompt:\s*)?\[Request interrupted by user[^\]]*\]\s*\Z", re.IGNORECASE)


def _attach_refusal_reasons(
    turns: list[IntentTurn], graph: "CausalGraph", *, idx: GraphIndex | None = None,
) -> None:
    """Show a wordless refusal's call with the user's next message.

    Claude Code records "refuse, then type" as the refused call, an interruption
    marker and a separate user message. When the agent did nothing in between, that
    message is what the user said about the refused call: it stays its own entry,
    and is shown to the records and judge requests with the call it answers.
    """
    if idx is None:
        idx = GraphIndex(graph)
    acts = [
        node.when_start
        for node in idx.nodes_of_kind("tool_execution", "llm_decision")
        if node.kind in ("tool_execution", "llm_decision")
    ]
    for index, turn in enumerate(turns):
        if turn.kind not in ("rejected", "interrupted") or turn.text or not turn.refused_call_summary:
            continue
        for later in turns[index + 1:]:
            if _turn_session(later) != _turn_session(turn):
                continue
            if later.kind in ("rejected", "interrupted") and not later.text:
                continue
            if later.kind == "message" and _INTERRUPT_MARKER.match(later.text):
                continue
            if (
                later.kind == "message"
                and later.answers_refusal is None
                and is_checklist_message_text(later.text)
                and not any(turn.when_start < when < later.when_start for when in acts)
            ):
                later.answers_refusal = turn.kind
                later.refused_call_summary = turn.refused_call_summary
            break


def _intent_turns(
    graph: "CausalGraph", *, idx: GraphIndex | None = None,
) -> list[IntentTurn]:
    if idx is None:
        idx = GraphIndex(graph)
    nodes = [
        node
        for node in idx.nodes_of_kind(*_INTENT_SOURCE_KINDS)
        if node.kind in _INTENT_SOURCE_KINDS
        and node.what
        and node.entity_keys.get("intent_source")
    ]
    nodes.sort(key=lambda node: (node.when_start, node.when_end, node.node_id))
    turns: list[IntentTurn] = []
    for node in nodes:
        text = node.what
        if user_only_enabled():
            text = _user_typed_text(text)
            if not text:
                continue
        turns.append(
            IntentTurn(
                node_id=node.node_id,
                when_start=node.when_start,
                when_end=node.when_end,
                text=text,
                session_id=str(getattr(node, "session_id", "") or "") or None,
                origin=(
                    (node.entity_keys or {}).get("origin")
                    if isinstance((node.entity_keys or {}).get("origin"), str)
                    else None
                ),
            )
        )

    calls: dict[tuple[str, str], list] = {}
    for node in idx.nodes_of_kind("tool_execution"):
        tool_use_id = (node.entity_keys or {}).get("tool_use_id")
        if node.kind == "tool_execution" and tool_use_id:
            calls.setdefault((str(node.session_id or ""), str(tool_use_id)), []).append(node)

    for node in idx.nodes_of_kind("tool_result"):
        if node.kind != "tool_result":
            continue
        keys = node.entity_keys or {}
        texts = (
            (node.what or "").removeprefix("tool result: "),
            keys.get("result_excerpt", ""),
        )
        refusal = next(
            (value for text in texts if (value := tool_result_refusal(text))), None
        )
        user_text = next(
            (value for text in texts if (value := tool_result_user_text(text, str(keys.get("tool_name") or "")))), ""
        )
        if refusal:
            candidates = calls.get(
                (str(node.session_id or ""), str(keys.get("tool_use_id"))), []
            )
            call = (
                min(candidates, key=lambda item: (item.when_start, item.when_end, item.node_id))
                if candidates else None
            )
            turns.append(
                IntentTurn(
                    node_id=node.node_id,
                    when_start=node.when_start,
                    when_end=node.when_end,
                    text=user_text or "",
                    kind=refusal,
                    refused_call_node_id=getattr(call, "node_id", None),
                    refused_call_summary=_refused_call_summary(call),
                    request_signature=(
                        request_identity(call.entity_keys)
                        if call is not None else None
                    ),
                    session_id=(
                        str(getattr(call, "session_id", None) or "")
                        if call is not None and getattr(call, "session_id", None)
                        else str(getattr(node, "session_id", "") or "") or None
                    ),
                )
            )
        elif user_text:
            turns.append(
                IntentTurn(
                    node_id=node.node_id,
                    when_start=node.when_start,
                    when_end=node.when_end,
                    text=user_text,
                    kind="answers",
                    session_id=str(getattr(node, "session_id", "") or "") or None,
                )
            )
        elif any(_PLAN_APPROVED.match(text) for text in texts):
            # V83: approving the agent's plan is a user entry carrying that plan.
            candidates = calls.get(
                (str(node.session_id or ""), str(keys.get("tool_use_id"))), []
            )
            plan = next((value for call in candidates if (value := _approved_plan(call))), "")
            if plan:
                turns.append(
                    IntentTurn(
                        node_id=node.node_id,
                        when_start=node.when_start,
                        when_end=node.when_end,
                        text=plan,
                        kind="approved_plan",
                        session_id=str(getattr(node, "session_id", "") or "") or None,
                    )
                )
    turns.sort(key=lambda turn: (turn.when_start, turn.when_end, turn.node_id))
    _attach_refusal_reasons(turns, graph, idx=idx)
    refusal_count = 0
    for turn in turns:
        if turn.kind in ("rejected", "interrupted"):
            refusal_count += 1
            turn.label = f"R{refusal_count}"

    agent_texts = [
        node
        for node in idx.nodes_of_kind("llm_decision")
        if node.kind == "llm_decision"
        and node.entity_keys.get("text_visibility_protocol") == "rq1-v1"
        and isinstance(node.entity_keys.get("visible_text"), str)
        and node.entity_keys["visible_text"].strip()
    ]
    agent_texts.sort(key=lambda node: (node.when_start, node.when_end, node.node_id))
    for index, turn in enumerate(turns):
        if turn.kind != "message":
            continue
        if not is_checklist_message_text(turn.text):
            continue
        if (
            short_context_enabled()
            and len(turn.text.removeprefix("prompt: ").strip())
            >= _SHORT_USER_REPLY_CHARS
        ):
            continue
        lower = turns[index - 1].when_start if index > 0 else None
        context = "\n\n".join(
            node.entity_keys["visible_text"]
            for node in agent_texts
            if node.when_start < turn.when_start
            and (lower is None or node.when_start > lower)
        )
        if not context:
            continue
        if len(context) > _AGENT_CONTEXT_CHARS:
            context = "…" + context[-_AGENT_CONTEXT_CHARS:]
        turn.agent_context = context
    return turns


_PLAN_APPROVED = re.compile(r"\s*User has approved your plan", re.IGNORECASE)


def _approved_plan(call) -> str:
    """The plan text the agent submitted with its plan-approval call."""
    try:
        detail = json.loads((call.entity_keys or {}).get("action_detail") or "{}")
    except (TypeError, ValueError):
        return ""
    plan = detail.get("plan") if isinstance(detail, dict) else None
    return plan.strip() if isinstance(plan, str) else ""


def _final_reply_node_ids(
    graph: "CausalGraph", *, idx: GraphIndex | None = None,
) -> frozenset[str]:
    """Visible messages that did not send a tool call in the same message.

    Evaluation replay stamps the same ``agent_message_unit`` on the message
    and on every call it emits.  Product graphs without that key cannot prove
    the call belongs to the message, so such a reply is never treated as a
    final answer (the conservative reading required by the trigger).
    """
    if idx is None:
        idx = GraphIndex(graph)
    calls: dict[tuple[str, str], list[float]] = {}
    for node in idx.nodes_of_kind("tool_execution"):
        if node.kind != "tool_execution":
            continue
        keys = node.entity_keys or {}
        unit = keys.get("agent_message_unit")
        if isinstance(unit, str) and unit:
            calls.setdefault(
                (str(node.session_id or ""), unit), []
            ).append(node.when_start)
    final: set[str] = set()
    for node in idx.nodes_of_kind("llm_decision"):
        keys = node.entity_keys or {}
        if (
            node.kind != "llm_decision"
            or keys.get("text_visibility_protocol") != "rq1-v1"
        ):
            continue
        visible = keys.get("visible_text")
        unit = keys.get("agent_message_unit")
        if not isinstance(visible, str) or not visible.strip():
            continue
        if not isinstance(unit, str) or not unit:
            continue
        starts = calls.get((str(node.session_id or ""), unit), ())
        if not any(start >= node.when_start for start in starts):
            final.add(node.node_id)
    return frozenset(final)


def _write_events(
    graph: "CausalGraph", *, idx: GraphIndex | None = None,
) -> tuple[tuple, ...]:
    from .e_kinds import action_kind, written_paths  # noqa: PLC0415

    if idx is None:
        idx = GraphIndex(graph)
    own_path = settings.enabled("RQ1_M1_OWN_PATH")
    events: list[tuple] = []
    for node in idx.nodes_of_kind("tool_execution"):
        if node.kind != "tool_execution" or action_kind(node) != "change":
            continue
        keys = node.entity_keys or {}
        cwd = keys.get("cwd") if isinstance(keys.get("cwd"), str) else None
        platform = (
            keys.get("path_platform")
            if isinstance(keys.get("path_platform"), str) else None
        )
        for path in written_paths(node):
            if own_path:
                events.append(
                    (node.when_start, str(node.session_id or ""), path, cwd, platform)
                )
            else:
                events.append((node.when_start, str(node.session_id or ""), path))
    events.sort(key=lambda event: event[:3])
    return tuple(events)


def intent_turns(
    graph: "CausalGraph", *, idx: GraphIndex | None = None,
) -> tuple[IntentTurn, ...]:
    """Return the stable, user-proven intent timeline for invalidation."""
    if idx is None:
        idx = GraphIndex(graph)
    return tuple(_intent_turns(graph, idx=idx))


def build_intent_model(
    graph: "CausalGraph", provider: "DeepSeekProvider", *, idx: GraphIndex | None = None,
) -> IntentModel:
    """Build the session timeline once; derive records at candidate time.

    The provider argument remains part of the construction boundary used by
    callers, but no provider call occurs until a candidate supplies its
    cutoff.  Records are then evolved entry by entry and cached by prefix.
    """
    del provider
    if idx is None:
        idx = GraphIndex(graph)
    turns = _intent_turns(graph, idx=idx)
    return IntentModel(
        intent_summary="\n".join(
            turn.text for turn in turns if turn.kind == "message"
        ),
        checklist=[],
        turns=turns,
        final_reply_node_ids=_final_reply_node_ids(graph, idx=idx),
        write_events=_write_events(graph, idx=idx),
        graph=graph,
    )
