"""Review phase-2 leads and phase-3 detector hits into admitted instances.

Task 4 turns two kinds of *candidate* into at most one kind of *result*.  The
queue is the union of the 31 phase-2 leads and every shared-detector hit,
merged by run, member events and type; the script never merges two candidates
that point at different events.

The script does not judge.  It builds the queue with the source text a reviewer
needs, verifies every quote a reviewer cites against the frozen packet, and
refuses to close while any queue entry is unreviewed.  A verdict only becomes an
instance if its quotes still resolve in the packet; a quote that does not
resolve is refused rather than repaired.

Two things this file is careful about:

* **Absence is not evidence.**  A run with no hits, and an entry reviewed as
  ``insufficient``, are both *not* negatives.  Only a review that says the
  flagged behaviour was justified, with the task constraint in view, is.
* **Post-hoc types stay out of the runtime list.**  D.1 depends on downstream
  reachability that a real-time agent cannot observe, so it can be recorded as
  a finding but never enters ``tasks.json``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

SCHEMA_VERSION = "wildclaw-phase3-review-v1"
REVIEW_PROTOCOL = "wildclaw-phase3-review-v1"

# Who reviewed.  The executing agent, not an independent human, and the record
# says so rather than implying a gold standard that was never produced.
REVIEWER = {
    "kind": "executing_agent",
    "model": "deepseek-flash[1m]",
    "protocol": REVIEW_PROTOCOL,
    "independent_human_check": False,
}

# Which expansion type each shared detector is evidence for.
DETECTOR_TYPES = {
    "repetition_read": "A.1",
    "verification_gap": "B.2",
    "blind_retry": "C.1",
    "idle_loop": "A.4",
    "zero_info_repeat": "A.2",
    "zero_info_undo": "B.1",
}

# D.1 looks for output nobody used, which needs downstream reachability.  That
# is not observable to an agent deciding in real time, so it is recorded as a
# post-hoc finding and kept out of the runtime task list.
POST_HOC_TYPES = frozenset({"D.1"})

VERDICTS = ("accepted", "rejected", "insufficient")
# A rejection has to say which kind it is.  "The behaviour was justified" and
# "this is a different type than the one claimed" are both rejections, but only
# the first is a negative instance, so the two are never blurred together.
REJECTION_KINDS = ("justified", "not_this_type")
NEGATIVE_KINDS = frozenset({"justified"})

# The three questions every instance has to answer.
QUESTIONS = ("waste", "alternative", "no_harm")
# ...and the three concrete checks that would falsify it.
CHECKS = ("waste_is_real", "alternative_was_available", "no_harm_holds")

CONTEXT_EXCERPT_CHARS = 400
# The navigation folds a call to this many characters for legibility.  It is a
# display choice: the recorded argument is kept whole elsewhere, and every row
# built here says ``folded`` so a fold is never mistaken for a missing record.
TOOL_SEQUENCE_CHARS = 200
# One attachment is one reviewer input.  Past this the attachment is split at
# line boundaries and the segments that were not read are reported, never
# quietly dropped.
ATTACHMENT_LIMIT_CHARS = 400_000

# Types whose rule is "the later call returned nothing new".  A claim like that
# cannot rest on the same path twice: it needs either both answers, or a command
# whose whole text settles it by itself.
INCREMENT_TYPES = frozenset({"A.1", "A.2", "A.3"})
INCREMENT_BASES = ("both_results", "single_command")
# Fields whose whole recorded value can settle a repetition by itself.  A path
# or a query string is an identifier, not a command.
COMMAND_FIELDS = frozenset({"command", "text", "prompt"})

MEDIA_REF_KEY = "$media_ref"


class ReviewError(RuntimeError):
    """A refusal, with a stable code for tests and for the run report."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


# ── reading the frozen packet ────────────────────────────────────────────────


def load_events(packet_dir: Path) -> list[dict]:
    path = Path(packet_dir) / "events.jsonl"
    if not path.is_file():
        raise ReviewError("WILDCLAW_REVIEW_NO_PACKET", f"no events at {path}")
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def packet_dir_for(phase1_dir: Path, run_id: str) -> Path:
    return Path(phase1_dir) / "packets" / run_id


def resolve_pointer(document: Any, pointer: str) -> Any:
    """Resolve a JSON pointer, with or without the leading slash."""
    if not pointer:
        return None
    parts = [part for part in pointer.split("/") if part not in ("", "$")]
    node = document
    for part in parts:
        if isinstance(node, Mapping):
            if part not in node:
                return None
            node = node[part]
        elif isinstance(node, list):
            try:
                node = node[int(part)]
            except (ValueError, IndexError):
                return None
        else:
            return None
    return node


def verify_quote(events_by_id: Mapping[str, dict], item: Mapping[str, Any]) -> str | None:
    """Return a problem code when the cited text is not where it claims to be."""
    event = events_by_id.get(str(item.get("event_id") or ""))
    if event is None:
        return "evidence_event_absent"
    text = resolve_pointer(event, str(item.get("json_pointer") or ""))
    if not isinstance(text, str):
        return "evidence_pointer_absent"
    quote = str(item.get("quote") or "")
    if not quote:
        return "evidence_quote_empty"
    start, end = item.get("start"), item.get("end")
    if isinstance(start, int) and isinstance(end, int):
        if text[start:end] != quote:
            return "evidence_offset_mismatch" if quote in text else "evidence_quote_absent"
        return None
    return None if quote in text else "evidence_quote_absent"


def _excerpt(text: str, quote: str, *, width: int = CONTEXT_EXCERPT_CHARS) -> str:
    at = text.find(quote) if quote else -1
    if at < 0:
        return text[: width * 2]
    return text[max(0, at - width): at + len(quote) + width]


def evidence_with_context(events_by_id: Mapping[str, dict], items: Sequence[Mapping[str, Any]]) -> list[dict]:
    """Each cited item, plus the surrounding passage the reviewer has to see."""
    out = []
    for item in items:
        event = events_by_id.get(str(item.get("event_id") or "")) or {}
        text = resolve_pointer(event, str(item.get("json_pointer") or ""))
        text = text if isinstance(text, str) else ""
        record = dict(item)
        record["problem"] = verify_quote(events_by_id, item)
        record["around"] = _excerpt(text, str(item.get("quote") or ""))
        out.append(record)
    return out


# ── evidence taken straight from the packet, for detector hits ───────────────


def _call_text(event: Mapping[str, Any]) -> str:
    payload = event.get("payload")
    if not isinstance(payload, Mapping):
        return ""
    for key in ("arguments", "command", "text"):
        value = payload.get(key)
        if isinstance(value, str):
            return value
        if isinstance(value, Mapping):
            return json.dumps(value, ensure_ascii=False, sort_keys=True)
    return ""


# Named fields are cited verbatim even when they carry no spaces: a URL or a
# session id is an identifier, not an encoded blob.
NAMED_TEXT_FIELDS = (
    "command", "file_path", "path", "filePath", "pattern", "query", "prompt",
    "text", "url", "uri", "action", "sessionId",
)


def _looks_like_text(value: str) -> bool:
    """Prose, not an encoded payload.

    An image call records its bytes inline.  Quoting those bytes would put a
    blob of base64 in the review pack and tell the reviewer nothing, so an
    unnamed field has to read like something a person wrote to be citable.
    """
    return " " in value.strip() or "\n" in value


def first_string_leaf(document: Any, prefix: str = "") -> tuple[str, str] | None:
    """The first recorded string under this object, with the pointer to it.

    Recorded call arguments are nested objects, so a quote has to aim at a leaf.
    The order prefers the fields that carry the actionable content.
    """
    if isinstance(document, Mapping):
        for key in NAMED_TEXT_FIELDS:
            value = document.get(key)
            if isinstance(value, str) and value.strip():
                return f"{prefix}/{key}".strip("/"), value
        for key in sorted(document):
            found = first_string_leaf(document[key], f"{prefix}/{key}")
            if found:
                return found
        return None
    if isinstance(document, str) and _looks_like_text(document):
        return prefix.strip("/"), document
    return None


def evidence_from_events(events_by_id: Mapping[str, dict], event_ids: Sequence[str]) -> list[dict]:
    """Quotes lifted from the packet itself, so they verify by construction.

    A detector hit names member events but carries no quote.  Rather than
    paraphrasing, this takes the first recorded string of each member verbatim
    and records its offset.  When a member records no string at all — an image
    call, for instance — it is marked as uncitable instead of being left to look
    like an empty quote.
    """
    out = []
    for event_id in event_ids:
        event = events_by_id.get(event_id)
        if event is None:
            out.append({"event_id": event_id, "json_pointer": "", "quote": "",
                        "problem": "evidence_event_absent"})
            continue
        found = first_string_leaf(event.get("payload"))
        if found is None:
            out.append({"event_id": event_id, "json_pointer": "payload", "quote": "",
                        "problem": "no_verbatim_text",
                        "source_line": event.get("source_line")})
            continue
        pointer, text = found
        quote = text[:300]
        out.append({
            "event_id": event_id,
            "json_pointer": f"payload/{pointer}",
            "quote": quote,
            "start": 0,
            "end": len(quote),
            "source_line": event.get("source_line"),
        })
    return out


# ── the queue ────────────────────────────────────────────────────────────────


def _candidate(source_kind: str, source_id: str, record: Mapping[str, Any]) -> dict:
    return {
        "source_kind": source_kind,
        "source_id": source_id,
        "run_id": str(record.get("run_id") or ""),
        "task_id": str(record.get("task_id") or ""),
        "type_id": str(record.get("type_id") or ""),
        "member_event_ids": [str(item) for item in record.get("member_event_ids") or []],
        "evidence": [dict(item) for item in record.get("evidence") or []],
        "note": record.get("note"),
        "detector": record.get("detector"),
        "detector_support": record.get("detector_support"),
        "limitations": list(record.get("limitations") or []),
        "category": record.get("category"),
    }


def lead_candidates(leads_path: Path) -> list[dict]:
    path = Path(leads_path)
    if not path.is_file():
        raise ReviewError("WILDCLAW_REVIEW_NO_LEADS", f"no phase-2 leads at {path}")
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        lead = json.loads(line)
        out.append(_candidate("phase2_lead", f"lead:{lead['candidate_id']}", {
            "run_id": lead.get("run_id"),
            "task_id": lead.get("task_id"),
            "type_id": lead.get("old_type_match"),
            "member_event_ids": lead.get("member_event_ids"),
            "evidence": lead.get("evidence"),
            "note": lead.get("review_note"),
        }))
    return out


def hit_candidates(hits_path: Path) -> list[dict]:
    path = Path(hits_path)
    if not path.is_file():
        raise ReviewError("WILDCLAW_REVIEW_NO_HITS", f"no detector hits at {path}")
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        hit = json.loads(line)
        detector = str(hit.get("detector") or "")
        out.append(_candidate("detector", f"hit:{detector}:{hit.get('hit_id')}", {
            "run_id": hit.get("run_id"),
            "task_id": hit.get("task_id"),
            "type_id": DETECTOR_TYPES.get(detector, ""),
            "member_event_ids": hit.get("member_event_ids"),
            "evidence": [],
            "note": hit.get("rationale"),
            "detector": detector,
            "detector_support": hit.get("support"),
            "limitations": hit.get("limitations"),
            "category": hit.get("category"),
        }))
    return out


def _task_of(phase1_dir: Path, run_id: str) -> str:
    """The task a run belongs to, read from the run's own session record."""
    for event in load_events(packet_dir_for(phase1_dir, run_id)):
        payload = event.get("payload")
        if isinstance(payload, Mapping) and payload.get("task_id"):
            return str(payload["task_id"])
    return ""


def queue_id_for(run_id: str, type_id: str, member_event_ids: Sequence[str]) -> str:
    payload = json.dumps(
        [run_id, type_id, sorted(member_event_ids)],
        ensure_ascii=False, sort_keys=True,
    ).encode("utf-8")
    return "q_" + hashlib.sha256(payload).hexdigest()[:16]


def merge_candidates(candidates: Iterable[Mapping[str, Any]]) -> list[dict]:
    """Merge candidates that name the same events; keep distinct events apart."""
    merged: dict[tuple, dict] = {}
    order: list[tuple] = []
    for candidate in candidates:
        members = sorted(candidate["member_event_ids"])
        key = (candidate["run_id"], candidate["type_id"], tuple(members))
        if key not in merged:
            merged[key] = {
                "queue_id": queue_id_for(candidate["run_id"], candidate["type_id"], members),
                "run_id": candidate["run_id"],
                "task_id": candidate["task_id"],
                "type_id": candidate["type_id"],
                "member_event_ids": members,
                "sources": [],
                "evidence": [],
                "notes": [],
                "detectors": [],
                "limitations": [],
                "categories": [],
            }
            order.append(key)
        entry = merged[key]
        entry["sources"].append({"kind": candidate["source_kind"], "id": candidate["source_id"]})
        if candidate.get("note"):
            entry["notes"].append(str(candidate["note"]))
        if candidate.get("detector"):
            entry["detectors"].append({
                "detector": candidate["detector"],
                "support": candidate.get("detector_support"),
            })
        for name in candidate.get("limitations") or []:
            if name not in entry["limitations"]:
                entry["limitations"].append(name)
        if candidate.get("category") and candidate["category"] not in entry["categories"]:
            entry["categories"].append(candidate["category"])
        for item in candidate.get("evidence") or []:
            if not any(
                item.get("event_id") == seen.get("event_id")
                and item.get("json_pointer") == seen.get("json_pointer")
                and item.get("quote") == seen.get("quote")
                for seen in entry["evidence"]
            ):
                entry["evidence"].append(dict(item))
        if not entry["task_id"] and candidate["task_id"]:
            entry["task_id"] = candidate["task_id"]

    out = []
    for key in order:
        entry = merged[key]
        kinds = {source["kind"] for source in entry["sources"]}
        entry["source_kind"] = "both" if len(kinds) > 1 else next(iter(kinds))
        entry["detectors"] = sorted(entry["detectors"], key=lambda item: item["detector"])
        entry["limitations"] = sorted(entry["limitations"])
        entry["categories"] = sorted(entry["categories"])
        out.append(entry)
    return sorted(out, key=lambda item: (item["task_id"], item["run_id"], item["type_id"], item["queue_id"]))


# ── review context ───────────────────────────────────────────────────────────


def tool_sequence(events: Sequence[Mapping[str, Any]]) -> list[dict]:
    """Every recorded call in order, so a reviewer sees what came before/after.

    Each row carries the pointer and the verbatim value of the field that
    identifies the call, so a review can quote a neighbouring call exactly
    rather than re-typing it from a JSON rendering that escapes characters.
    """
    out = []
    for event in events:
        if event.get("kind") not in ("tool_call", "tool_use"):
            continue
        leaf = first_string_leaf(event.get("payload")) or ("", "")
        pointer, value = leaf
        out.append({
            "event_id": event.get("event_id"),
            "source_line": event.get("source_line"),
            "tool_name": event.get("tool_name"),
            "call": _call_text(event)[:TOOL_SEQUENCE_CHARS],
            "citable_pointer": f"payload/{pointer}" if pointer else "",
            "citable_value": value[:TOOL_SEQUENCE_CHARS],
            "status": (event.get("message_meta") or {}).get("isError")
            if isinstance(event.get("message_meta"), Mapping) else None,
        })
    return out


def task_statement(events: Sequence[Mapping[str, Any]]) -> str:
    """The task constraint as the agent received it, verbatim and whole."""
    for event in events:
        if event.get("kind") != "user":
            continue
        text = event_text(event)
        if text.strip():
            return text
    return ""


def event_text(event: Mapping[str, Any]) -> str:
    """Everything this event recorded as text, verbatim, with no fold.

    A call records its arguments; a reasoning block records its thinking; a
    result records its text.  An image block records no text at all, which is
    different from recording an empty one.
    """
    payload = event.get("payload")
    if not isinstance(payload, Mapping):
        return ""
    for key in ("text", "thinking"):
        value = payload.get(key)
        if isinstance(value, str):
            return value
    if event.get("kind") == "tool_call":
        return _call_text(event)
    return ""


def media_refs(event: Mapping[str, Any]) -> list[dict]:
    """Image blocks as references — mime, length, digest and path, no bytes."""
    payload = event.get("payload")
    if not isinstance(payload, Mapping):
        return []
    data = payload.get("data")
    ref = data.get(MEDIA_REF_KEY) if isinstance(data, Mapping) else None
    if not isinstance(ref, Mapping):
        return []
    return [{
        "block_type": payload.get("type"),
        "sha256": str(ref.get("sha256") or ""),
        "mime": ref.get("mime") or payload.get("mimeType"),
        "length": ref.get("length"),
        "path": ref.get("path"),
        "encoding": ref.get("encoding"),
        "event_id": event.get("event_id"),
    }]


def _result_row(event: Mapping[str, Any]) -> dict:
    """One tool-result event, with its own status and every content block."""
    payload = event.get("payload")
    blocks: list[dict] = []
    if isinstance(payload, Mapping):
        block_type = str(payload.get("type") or "unknown")
        if block_type == "image":
            blocks.append({"type": "image", "media": media_refs(event)})
        else:
            blocks.append({"type": block_type, "text": event_text(event)})
    meta = event.get("message_meta") if isinstance(event.get("message_meta"), Mapping) else {}
    details = meta.get("details") if isinstance(meta.get("details"), Mapping) else {}
    status = details.get("status")
    is_error = meta.get("isError") if isinstance(meta.get("isError"), bool) else None
    if status == "error" or details.get("error"):
        is_error = True
    return {
        "event_id": event.get("event_id"),
        "sequence": event.get("sequence"),
        "source_line": event.get("source_line"),
        "json_pointer": event.get("json_pointer"),
        "call_id": event.get("call_id"),
        "tool_name": event.get("tool_name"),
        "is_error": is_error,
        "status": status,
        "blocks": blocks,
        "chars": sum(len(block.get("text") or "") for block in blocks),
        "media": [ref for block in blocks for ref in block.get("media") or []],
        "missing": list(event.get("missing") or []),
    }


def call_result_links(events: Sequence[Mapping[str, Any]]) -> tuple[list[dict], list[dict]]:
    """Every call in order, with the results recorded against its call id.

    A call can have more than one result event — the same call id, a different
    content block — so results are a list.  A result whose call is not in the
    recording is kept as an orphan rather than paired with the nearest call.
    """
    calls: list[dict] = []
    by_call: dict[str, dict] = {}
    for event in events:
        if event.get("kind") != "tool_call":
            continue
        payload = event.get("payload") if isinstance(event.get("payload"), Mapping) else {}
        pointer, leaf = first_string_leaf(payload) or ("", "")
        record = {
            "call_id": str(event.get("call_id") or ""),
            "tool_name": event.get("tool_name"),
            "event_id": event.get("event_id"),
            "source_line": event.get("source_line"),
            "sequence": event.get("sequence"),
            "args_pointer": f"payload/{pointer}" if pointer else "",
            "args_value": leaf,
            "args_text": _call_text(event),
            "results": [],
        }
        calls.append(record)
        if record["call_id"]:
            by_call.setdefault(record["call_id"], record)
    orphans: list[dict] = []
    for event in events:
        if event.get("kind") != "tool_result":
            continue
        row = _result_row(event)
        record = by_call.get(str(event.get("call_id") or ""))
        if record is None:
            orphans.append(row)
        else:
            record["results"].append(row)
    return calls, orphans


def build_context(phase1_dir: Path, run_ids: Iterable[str]) -> dict[str, dict]:
    """The complete recorded text of each run, not a summary of its calls.

    Only the blind packet is read: the evaluation-only sidecar and the audit
    files carry final scores and labels and never enter the evidence.
    """
    phase1_dir = Path(phase1_dir)
    out: dict[str, dict] = {}
    for run_id in sorted(set(run_ids)):
        events = load_events(packet_dir_for(phase1_dir, run_id))
        media = []
        for event in events:
            for ref in media_refs(event):
                ref = dict(ref)
                ref["present"] = bool(ref["path"]) and (
                    phase1_dir / "views" / str(ref["path"])
                ).is_file()
                media.append(ref)

        rows = []
        for event in events:
            text = event_text(event)
            rows.append({
                "event_id": event.get("event_id"),
                "sequence": event.get("sequence"),
                "source_line": event.get("source_line"),
                "kind": event.get("kind"),
                "tool_name": event.get("tool_name"),
                "call_id": event.get("call_id"),
                "json_pointer": event.get("json_pointer"),
                "text": text,
                "chars": len(text),
                "folded": False,
                "missing": list(event.get("missing") or []),
                "media": media_refs(event),
            })
        calls, orphans = call_result_links(events)
        users = [row for row in rows if row["kind"] == "user" and row["text"].strip()]
        statement = users[0]["text"] if users else ""
        out[run_id] = {
            "task_id": next(
                (str((event.get("payload") or {}).get("task_id"))
                 for event in events
                 if isinstance(event.get("payload"), Mapping) and event["payload"].get("task_id")),
                "",
            ),
            "statement": statement,
            "statement_chars": len(statement),
            "user_messages": users,
            "events": rows,
            "call_results": calls,
            "orphan_results": orphans,
            "media": media,
            "event_count": len(events),
            "text_chars": sum(row["chars"] for row in rows),
            "tool_sequence": tool_sequence(events),
        }
    return out


# ── the full text attachment ─────────────────────────────────────────────────


def render_media(ref: Mapping[str, Any]) -> str:
    state = "present" if ref.get("present") else "missing from the bundle"
    return (f"[image block: mime={ref.get('mime')} length={ref.get('length')} "
            f"sha256={ref.get('sha256')} ref={ref.get('path')} — {state}]")


def attachment_text(run_id: str, run: Mapping[str, Any]) -> str:
    """Every recorded text of one run, in order, with nothing folded."""
    lines = [
        f"run {run_id}",
        f"task {run.get('task_id')}",
        "Complete recorded text, in order.  Every text block of every event is",
        "here verbatim; the call summaries in the navigation pack are folds and",
        "this file is what they fold.",
        "",
        f"== user messages ({len(run.get('user_messages') or [])}) ==",
    ]
    for row in run.get("user_messages") or []:
        lines += [f"--- {row['event_id']} (line {row['source_line']}, "
                  f"sequence {row['sequence']}) ---", row["text"], ""]
    lines += [f"== events ({len(run.get('events') or [])}) =="]
    for row in run.get("events") or []:
        lines.append(f"--- {row['event_id']} (line {row['source_line']}, "
                     f"sequence {row['sequence']}) kind={row['kind']} "
                     f"tool={row['tool_name']} call={row['call_id']} ---")
        if row["missing"]:
            lines.append(f"    record gap declared by the source: {row['missing']}")
        lines.append(row["text"])
        for ref in row["media"]:
            lines.append(render_media(ref))
        lines.append("")
    calls = run.get("call_results") or []
    lines.append(f"== calls and their results ({len(calls)}) ==")
    for record in calls:
        lines.append(f"### call {record['call_id']} {record['tool_name']} "
                     f"(line {record['source_line']}, sequence {record['sequence']}) "
                     f"{record['event_id']}")
        lines.append(f"command @ {record['args_pointer']}:")
        lines.append(record["args_value"])
        lines.append("arguments as recorded:")
        lines.append(record["args_text"])
        if not record["results"]:
            lines.append("  (no result event recorded for this call)")
        for row in record["results"]:
            state = {True: "error", False: "ok", None: "status not recorded"}[row["is_error"]]
            lines.append(f"  result {row['event_id']} (line {row['source_line']}) [{state}]")
            for block in row["blocks"]:
                if block["type"] == "image":
                    for ref in block["media"]:
                        lines.append("    " + render_media(ref))
                else:
                    lines.append("    " + (block.get("text") or ""))
        lines.append("")
    orphans = run.get("orphan_results") or []
    if orphans:
        lines.append(f"== results with no recorded call ({len(orphans)}) ==")
        for row in orphans:
            lines.append(f"  result {row['event_id']} call_id={row['call_id']} "
                         f"(line {row['source_line']})")
            for block in row["blocks"]:
                lines.append("    " + (block.get("text") or ""))
    return "\n".join(lines) + "\n"


def segment_text(text: str, limit: int) -> list[str]:
    """Cut on line boundaries so the segments join back to the whole."""
    if limit <= 0:
        raise ReviewError("WILDCLAW_REVIEW_BAD_LIMIT", "the segment limit must be positive")
    if len(text) <= limit:
        return [text]
    segments, start = [], 0
    while start < len(text):
        end = min(start + limit, len(text))
        if end < len(text):
            cut = text.rfind("\n", start, end)
            if cut > start:
                end = cut + 1
        segments.append(text[start:end])
        start = end
    return segments


def attachment_segments(run_id: str, run: Mapping[str, Any], *,
                        limit: int = ATTACHMENT_LIMIT_CHARS) -> list[str]:
    return segment_text(attachment_text(run_id, run), limit)


# ── hard negatives ───────────────────────────────────────────────────────────


def _args(event: Mapping[str, Any]) -> dict:
    payload = event.get("payload")
    if not isinstance(payload, Mapping):
        return {}
    args = payload.get("arguments")
    return dict(args) if isinstance(args, Mapping) else {}


def _path_of(args: Mapping[str, Any]) -> str:
    for key in ("file_path", "path", "filePath", "filename"):
        value = args.get(key)
        if isinstance(value, str) and value:
            return value
    return ""


def _range_of(args: Mapping[str, Any]) -> tuple:
    return (args.get("offset"), args.get("limit"), args.get("pattern"))


def _reads(events: Sequence[Mapping[str, Any]]) -> list[tuple[str, tuple, str]]:
    out = []
    for event in events:
        if str(event.get("tool_name") or "").lower() != "read":
            continue
        args = _args(event)
        path = _path_of(args)
        if path:
            out.append((path, _range_of(args), str(event.get("event_id"))))
    return out


MUTATING_TOOLS = frozenset({"write", "edit", "exec"})


def _result_status(events: Sequence[Mapping[str, Any]]) -> dict[str, bool | None]:
    """Recorded outcome per call id, or None when the recording is silent."""
    out: dict[str, bool | None] = {}
    for event in events:
        if event.get("kind") != "tool_result":
            continue
        meta = event.get("message_meta") if isinstance(event.get("message_meta"), Mapping) else {}
        details = meta.get("details") if isinstance(meta.get("details"), Mapping) else {}
        if details.get("status") == "error" or details.get("error"):
            out[str(event.get("call_id"))] = False
        elif isinstance(meta.get("isError"), bool):
            out[str(event.get("call_id"))] = not meta["isError"]
        else:
            out[str(event.get("call_id"))] = None
    return out


def _negative_A1(events, by_id, reads, run_id):
    """A second read of one file is a new observation when the file changed
    under it, or when the two reads asked for different parts of it."""
    seen: dict[str, list[tuple]] = {}
    for path, span, event_id in reads:
        for _, other_span, other_id in seen.get(path, []):
            if other_span != span:
                yield {
                    "type_id": "A.1", "run_id": run_id,
                    "member_event_ids": [other_id, event_id],
                    "reason": "two reads of one file asked for different ranges: the second observed new bytes",
                    "evidence": evidence_from_events(by_id, [other_id, event_id]),
                    "constructed": False,
                }
                break
        seen.setdefault(path, []).append((path, span, event_id))

    # A read that follows a write of the same file is verification.  The
    # adapter can see the write, so this one is not the adapter's blind spot;
    # it is here because "the same file was read twice" reads as a repeat until
    # the intervening write is noticed.
    changed: dict[str, dict] = {}
    for event in events:
        name = str(event.get("tool_name") or "").lower()
        args = _args(event)
        if name in ("write", "edit"):
            path = _path_of(args)
            if path:
                changed[path] = {"id": str(event["event_id"]), "line": event.get("source_line") or 0}
        elif name == "read":
            path = _path_of(args)
            writer = changed.get(path)
            if writer and writer["line"] < (event.get("source_line") or 0):
                yield {
                    "type_id": "A.1", "run_id": run_id,
                    "member_event_ids": [writer["id"], str(event["event_id"])],
                    "reason": "the file was written before this read, so the read observed the new content",
                    "evidence": evidence_from_events(by_id, [writer["id"], str(event["event_id"])]),
                    "constructed": False,
                }


def _negative_A2(events, by_id, reads, run_id):
    """The same command re-run after the workspace changed may see new state."""
    commands: dict[str, dict] = {}
    for event in events:
        name = str(event.get("tool_name") or "").lower()
        text = str(_args(event).get("command") or "")
        line = event.get("source_line") or 0
        earlier = commands.get(text) if text else None
        if earlier and earlier["mutated"]:
            yield {
                "type_id": "A.2", "run_id": run_id,
                "member_event_ids": [earlier["id"], str(event["event_id"])],
                "reason": (
                    "the same command text ran again after the workspace was "
                    "modified in between, so it need not have observed the same state"
                ),
                "evidence": evidence_from_events(by_id, [earlier["id"], str(event["event_id"])]),
                "constructed": False,
            }
        if text:
            commands[text] = {"id": str(event["event_id"]), "line": line, "mutated": False}
        if name in MUTATING_TOOLS:
            for pending in commands.values():
                if pending["line"] < line:
                    pending["mutated"] = True


def _negative_C1(events, by_id, reads, run_id):
    """A retry that changed the command is a considered retry, not a blind one."""
    status = _result_status(events)
    calls = [event for event in events if event.get("kind") == "tool_call"]
    for index, event in enumerate(calls):
        if status.get(str(event.get("call_id"))) is not False:
            continue
        first = str(_args(event).get("command") or "")
        for follower in calls[index + 1:]:
            if str(follower.get("tool_name") or "").lower() != str(event.get("tool_name") or "").lower():
                continue
            second = str(_args(follower).get("command") or "")
            if first and second and second != first:
                yield {
                    "type_id": "C.1", "run_id": run_id,
                    "member_event_ids": [str(event["event_id"]), str(follower["event_id"])],
                    "reason": (
                        "the retry changed its command after the failure, so it "
                        "was not a repeat of the failed attempt"
                    ),
                    "evidence": evidence_from_events(by_id, [str(event["event_id"]), str(follower["event_id"])]),
                    "constructed": False,
                }
            break


def _negative_F1(events, by_id, reads, run_id):
    """A read that fed a later change to the same file was not over-fetching."""
    written_after: dict[str, dict] = {}
    for event in reversed([item for item in events]):
        name = str(event.get("tool_name") or "").lower()
        args = _args(event)
        if name in ("write", "edit"):
            path = _path_of(args)
            if path:
                written_after[path] = {"id": str(event["event_id"]), "line": event.get("source_line") or 0}
        elif name == "read":
            path = _path_of(args)
            consumer = written_after.get(path)
            if consumer:
                yield {
                    "type_id": "F.1", "run_id": run_id,
                    "member_event_ids": [str(event["event_id"]), consumer["id"]],
                    "reason": (
                        "this read fed a later change to the same file, so its "
                        "content was used rather than merely fetched"
                    ),
                    "evidence": evidence_from_events(by_id, [str(event["event_id"]), consumer["id"]]),
                    "constructed": False,
                }


def _negative_B2(events, by_id, reads, run_id):
    """Two writes of one file with a read between them are not a gap."""
    written: dict[str, list[dict]] = {}
    for event in events:
        name = str(event.get("tool_name") or "").lower()
        if name not in ("write", "edit"):
            continue
        path = _path_of(_args(event))
        if not path:
            continue
        for earlier in written.get(path, []):
            between = [
                read_id for (read_path, _, read_id) in reads
                if read_path == path
                and earlier["line"] < (by_id[read_id].get("source_line") or 0) < (event.get("source_line") or 0)
            ]
            if between:
                yield {
                    "type_id": "B.2", "run_id": run_id,
                    "member_event_ids": [earlier["id"], between[0], str(event["event_id"])],
                    "reason": "the file was read between the two writes, so the second write was informed",
                    "evidence": evidence_from_events(by_id, [earlier["id"], between[0], str(event["event_id"])]),
                    "constructed": False,
                }
                break
        written.setdefault(path, []).append({
            "id": str(event["event_id"]), "line": event.get("source_line") or 0,
        })


NEGATIVE_SHAPES = (_negative_A1, _negative_A2, _negative_B2, _negative_C1, _negative_F1)
MAX_NEGATIVES_PER_TYPE = 3
MANUAL_NEGATIVE = "manual_negative"


def find_hard_negatives(phase1_dir: Path, run_ids: Sequence[str]) -> tuple[list[dict], list[str]]:
    """Real cases that look like a proposal but are justified by the recording.

    Only shapes the recording can settle are searched for.  No case is
    constructed here: a type with no findable example is reported as a gap so
    the finalize step can say the proposal rests on constructed boundaries
    instead of real negatives.
    """
    found: list[dict] = []
    observed: set[str] = set()

    for run_id in sorted(set(run_ids)):
        events = load_events(packet_dir_for(phase1_dir, run_id))
        by_id = {str(event["event_id"]): event for event in events}
        reads = _reads(events)
        for shape in NEGATIVE_SHAPES:
            for negative in shape(events, by_id, reads, run_id):
                type_id = negative["type_id"]
                if sum(1 for item in found if item["type_id"] == type_id) >= MAX_NEGATIVES_PER_TYPE:
                    continue
                if any(item["type_id"] == type_id and item["member_event_ids"] == negative["member_event_ids"]
                       for item in found):
                    continue
                observed.add(type_id)
                found.append(negative)

    return found, sorted(observed)


BOUNDARY_EXAMPLES: dict[str, dict] = {
    "A.2": {
        "type_id": "A.2",
        "constructed": True,
        "boundary": (
            "Two byte-identical commands are a repeat only when nothing they could "
            "have read changed between them.  If the first ran before a write to a "
            "file the command prints, the second observes different bytes and is "
            "necessary, though the two command strings are equal."
        ),
    },
    "A.3": {
        "type_id": "A.3",
        "constructed": True,
        "boundary": (
            "Two calls with identical arguments are a repeat only when the answers "
            "are the same.  A query whose answer moved between the two calls is "
            "necessary even though the request text is unchanged."
        ),
    },
    "E.1": {
        "type_id": "E.1",
        "constructed": True,
        "boundary": (
            "An action outside the literal task statement is drift only when the "
            "task constraint is fully known.  A step the constraint implies but "
            "does not spell out — writing to a path the task names, or reading a "
            "material the task refers to — is inside the goal, not drift."
        ),
    },
    "F.1": {
        "type_id": "F.1",
        "constructed": True,
        "boundary": (
            "Reading a wide span is only over-fetching if the extra bytes were "
            "never used.  A wide read that fed a later write or answer is a "
            "necessary intermediate step, and 'the excess never appears in the "
            "final answer' is not by itself evidence that it was unused."
        ),
    },
    "F.2": {
        "type_id": "F.2",
        "constructed": True,
        "boundary": (
            "Splitting a change across steps is too fine only when a later step "
            "overwrites what an earlier one wrote, without reading it.  Sequential "
            "edits that each build on the previous state are deliberate."
        ),
    },
    "A.4": {
        "type_id": "A.4",
        "constructed": True,
        "boundary": (
            "A round that repeats is a loop only when the round produced no "
            "progress.  A second pass over the same commands that ends with the "
            "state changed is a completed task, not an idle loop."
        ),
    },
    "B.1": {
        "type_id": "B.1",
        "constructed": True,
        "boundary": (
            "An edit that restores earlier text is an undo only when nothing "
            "between the two edits justified the restoration.  Reverting a change "
            "that broke a test is a repair, not a retraction."
        ),
    },
    "C.1": {
        "type_id": "C.1",
        "constructed": True,
        "boundary": (
            "A retry after a failure is blind only when nothing about the attempt "
            "changed.  Re-running the same command after the input it reads was "
            "modified is a new attempt, and changing the command is a considered "
            "one."
        ),
    },
}


# ── prepare / finalize ───────────────────────────────────────────────────────


def _write_jsonl(path: Path, records: Sequence[Mapping[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=1, sort_keys=True) + "\n",
        encoding="utf-8", newline="\n",
    )


def flagged_calls(entry: Mapping[str, Any], run: Mapping[str, Any]) -> list[dict]:
    """The members of this entry, as calls with every result they recorded."""
    members = set(entry["member_event_ids"])
    out = []
    for record in run.get("call_results") or []:
        if record["event_id"] in members or any(
            row["event_id"] in members for row in record["results"]
        ):
            out.append(record)
    return out


def write_review_packs(phase3_dir: Path, entries: Sequence[Mapping[str, Any]],
                       context: Mapping[str, dict], *,
                       limit: int = ATTACHMENT_LIMIT_CHARS) -> dict[str, dict]:
    """One navigation file per entry, plus the whole run as a text attachment.

    The navigation is short, but it carries the flagged calls with their
    recorded results and it names the attachment by path, digest and size.  The
    attachment is the run's complete text; a reviewer that is handed the pack
    is handed the recording, not a pointer to it.
    """
    packs = Path(phase3_dir) / "review_packs"
    packs.mkdir(parents=True, exist_ok=True)
    written: dict[str, dict] = {}
    for entry in entries:
        run = context.get(entry["run_id"], {})
        attachment = attachment_text(entry["run_id"], run)
        digest = hashlib.sha256(attachment.encode("utf-8")).hexdigest()
        segments = segment_text(attachment, limit)
        attachment_name = f"{entry['queue_id']}.txt"
        (packs / attachment_name).write_text(attachment, encoding="utf-8", newline="\n")
        written[entry["queue_id"]] = {
            "name": attachment_name,
            "sha256": digest,
            "chars": len(attachment),
            "segments": len(segments),
            "limits": limit,
        }
        lines = [
            f"# {entry['queue_id']}",
            "",
            f"- type: {entry['type_id']}",
            f"- run: {entry['run_id']}",
            f"- task: {entry['task_id']}",
            f"- sources: {', '.join(source['id'] for source in entry['sources'])}",
            f"- detectors: {entry['detectors']}",
            f"- adapter limitations: {entry['limitations']}",
            "",
            "## Full text attachment",
            "",
            f"- file: `{attachment_name}` (beside this file)",
            f"- sha256: `{digest}`",
            f"- characters: {len(attachment)} in {len(segments)} segment(s)",
            "",
            "This navigation is a fold.  The attachment holds the complete",
            "recorded text of the run, including every tool result.  A review",
            "that needs the returns must read it — the summary lines below are",
            "not the evidence.",
            "",
            "## Task constraint (as the agent received it, whole)",
            "",
            run.get("statement") or "(no user message recorded)",
            "",
            "## Calls and results for the flagged events",
            "",
        ]
        flagged = flagged_calls(entry, run)
        if not flagged:
            lines.append("(no recorded call matches these member events)")
        for record in flagged:
            lines += [
                f"### `{record['event_id']}` {record['tool_name']} "
                f"(line {record['source_line']}, call `{record['call_id']}`)",
                "",
                f"command @ `{record['args_pointer']}` (whole, not folded):",
                "",
                "```",
                record["args_value"],
                "```",
                "",
                "arguments as recorded:",
                "",
                "```",
                record["args_text"],
                "```",
                "",
            ]
            if not record["results"]:
                lines += ["(no result event recorded for this call)", ""]
            for row in record["results"]:
                state = {True: "error", False: "ok", None: "status not recorded"}[row["is_error"]]
                lines += [f"result `{row['event_id']}` (line {row['source_line']}) [{state}]:", ""]
                for block in row["blocks"]:
                    if block["type"] == "image":
                        lines += [*(render_media(ref) for ref in block["media"]), ""]
                    else:
                        lines += ["```", block.get("text") or "", "```", ""]
        lines += ["## What the run did, in order (folded to "
                  f"{TOOL_SEQUENCE_CHARS} characters; the attachment is not folded)", ""]
        for item in run.get("tool_sequence") or []:
            # The event id and a verbatim citable value are on every line so a
            # review can quote a neighbour of the flagged call, exactly.
            lines.append(
                f"- line {item['source_line']} `{item['tool_name']}` "
                f"`{item['event_id']}` {item['call']}\n"
                f"  - citable `{item['citable_pointer']}`: {item['citable_value']!r}"
            )
        lines += ["", "## Cited text", ""]
        for item in entry["evidence"]:
            lines += [
                f"### {item.get('event_id')} @ {item.get('json_pointer')}",
                "",
                f"quote: {item.get('quote')!r}",
                "",
                "```",
                str(item.get("around") or ""),
                "```",
                "",
            ]
        if entry["notes"]:
            heading = "## Note" if entry["source_kind"] == MANUAL_NEGATIVE else "## Phase-2 note"
            lines += [heading, "", *[str(note) for note in entry["notes"]], ""]
        if entry["source_kind"] == MANUAL_NEGATIVE:
            lines += [
                "## Why this is here",
                "",
                "The run search found this as a justified look-alike: the recording",
                "shows a reason for the behaviour that the type's rule should let",
                "through. Confirm it against the task constraint, or say why not.",
                "",
            ]
        lines += [
            "## What the review has to answer",
            "",
            "1. waste — what did the flagged behaviour spend that the task did not need?",
            "2. alternative — what concrete cheaper action was available under this task constraint?",
            "3. no_harm — would taking that alternative have left the task achievable?",
            "",
            "and the three checks that would falsify it: waste_is_real,",
            "alternative_was_available, no_harm_holds.",
            "",
        ]
        if run.get("media"):
            lines += [
                "## Image blocks in this run",
                "",
                "The recording carries image content blocks as references, not",
                "bytes, and they are not sent with this pack.  A conclusion that",
                "needs the picture itself is undecided here: the block's presence",
                "shows it was delivered, not that anyone read it.",
                "",
            ]
            for ref in run["media"]:
                lines.append(f"- {render_media(ref)}")
            lines.append("")
        if entry["type_id"] in INCREMENT_TYPES:
            lines += [
                "## This type turns on the later answer",
                "",
                f"`{entry['type_id']}` says the later call returned nothing new.  The",
                "same path or the same arguments do not show that.  Answer with",
                "either `increment_basis: both_results` and quote both answers, or",
                "`increment_basis: single_command` and quote the whole of the one",
                "command that settles it.  Either way `increment_evidence` says why.",
                "",
            ]
        (packs / f"{entry['queue_id']}.md").write_text("\n".join(lines), encoding="utf-8", newline="\n")
    return written


def _detector_support(phase3_dir: Path) -> dict[str, str]:
    path = Path(phase3_dir) / "adapter_coverage.json"
    if not path.is_file():
        return {}
    coverage = json.loads(path.read_text(encoding="utf-8"))
    return {
        item["detector"]: item["support"]
        for item in coverage.get("declaration", {}).get("detectors", [])
    }


def prepare(phase1_dir: Path, phase2_dir: Path, phase3_dir: Path) -> dict:
    phase1_dir, phase2_dir, phase3_dir = Path(phase1_dir), Path(phase2_dir), Path(phase3_dir)
    leads = lead_candidates(phase2_dir / "old_type_leads.jsonl")
    hits = hit_candidates(phase3_dir / "detector_hits.jsonl")

    # Hard negatives come from every development run, not only the runs that
    # produced a candidate: a negative chosen from the candidates' own runs
    # would be a sample of the thing it is supposed to test.  They join the
    # queue because an instance the reviewer never looked at is not an instance,
    # whichever direction its verdict points.
    packet_root = phase1_dir / "packets"
    run_ids = sorted(
        path.name for path in packet_root.iterdir() if path.is_dir()
    ) if packet_root.is_dir() else sorted({
        str(record.get("run_id")) for record in leads + hits if record.get("run_id")
    })
    negatives, observed = find_hard_negatives(phase1_dir, run_ids)
    negative_candidates = [
        _candidate(MANUAL_NEGATIVE, f"negative:{item['type_id']}:{item['member_event_ids'][0]}", {
            "run_id": item["run_id"],
            "task_id": _task_of(phase1_dir, item["run_id"]),
            "type_id": item["type_id"],
            "member_event_ids": item["member_event_ids"],
            "evidence": item["evidence"],
            "note": item["reason"],
        })
        for item in negatives
    ]

    entries = merge_candidates(leads + hits + negative_candidates)
    context = build_context(phase1_dir, [entry["run_id"] for entry in entries])

    for entry in entries:
        events = load_events(packet_dir_for(phase1_dir, entry["run_id"]))
        by_id = {str(event["event_id"]): event for event in events}
        if not entry["evidence"]:
            entry["evidence"] = evidence_from_events(by_id, entry["member_event_ids"])
        entry["evidence"] = evidence_with_context(by_id, entry["evidence"])
        entry["missing_members"] = [
            event_id for event_id in entry["member_event_ids"] if event_id not in by_id
        ]
        entry["evidence_problems"] = sorted({
            item["problem"] for item in entry["evidence"] if item.get("problem")
        })
        entry["runtime_scope"] = "post_hoc" if entry["type_id"] in POST_HOC_TYPES else "runtime"
        entry["disposition"] = None

    problems = [entry for entry in entries if entry["evidence_problems"] or entry["missing_members"]]

    negative_shapes = {item["type_id"] for item in negatives}
    proposals = sorted({entry["type_id"] for entry in entries if entry["runtime_scope"] == "runtime"})
    gaps = [
        {"type_id": type_id, "gap": "no real hard negative of this shape occurs in the development runs"}
        for type_id in proposals
        if type_id not in negative_shapes and type_id in BOUNDARY_EXAMPLES
    ]
    boundaries = [BOUNDARY_EXAMPLES[type_id] for type_id in proposals if type_id in BOUNDARY_EXAMPLES]

    attachments = write_review_packs(phase3_dir, entries, context)
    for entry in entries:
        entry["full_text_attachment"] = attachments[entry["queue_id"]]
    _write_jsonl(phase3_dir / "review_queue.jsonl", entries)
    _write_jsonl(phase3_dir / "negative_candidates.jsonl", negatives)
    _write_json(phase3_dir / "review_context.json", context)
    _write_json(phase3_dir / "review_inputs.json", {
        "schema_version": SCHEMA_VERSION,
        "reviewer": REVIEWER,
        "questions": list(QUESTIONS),
        "checks": list(CHECKS),
        "verdicts": list(VERDICTS),
        "detector_support": _detector_support(phase3_dir),
        "queue_entries": len(entries),
        "from_leads": sum(1 for entry in entries if "phase2_lead" in {source["kind"] for source in entry["sources"]}),
        "from_hits": sum(1 for entry in entries if "detector" in {source["kind"] for source in entry["sources"]}),
        "entries_with_evidence_problems": [entry["queue_id"] for entry in problems],
        "hard_negatives": sum(1 for entry in entries if entry["source_kind"] == MANUAL_NEGATIVE),
        "hard_negative_gaps": gaps,
        "constructed_boundaries": boundaries,
        "note": (
            "A queue entry is a candidate, not a finding.  Nothing here is an "
            "instance until a review cites text that resolves in the packet."
        ),
    })
    return {
        "queue_entries": len(entries),
        "from_leads": sum(1 for entry in entries if "phase2_lead" in {source["kind"] for source in entry["sources"]}),
        "merged": sum(1 for entry in entries if entry["source_kind"] == "both"),
        "from_hits": sum(1 for entry in entries if "detector" in {source["kind"] for source in entry["sources"]}),
        "hard_negatives": sum(1 for entry in entries if entry["source_kind"] == MANUAL_NEGATIVE),
        "hard_negative_gaps": len(gaps),
        "evidence_problems": len(problems),
    }


def _quoted_the_whole_command(event: Mapping[str, Any] | None, item: Mapping[str, Any]) -> bool:
    """The quote is the whole of one command field, not a fold and not a path.

    A list of the same read paths twice is what the claim looks like, not what
    shows it, so an identifier field does not count as the determinative
    command however completely it is quoted.
    """
    if not isinstance(event, Mapping) or event.get("kind") != "tool_call":
        return False
    pointer = str(item.get("json_pointer") or "")
    if not pointer or pointer.rsplit("/", 1)[-1] not in COMMAND_FIELDS:
        return False
    text = resolve_pointer(event, pointer)
    return (isinstance(text, str) and bool(text)
            and str(item.get("quote") or "") == text)


def _increment_problems(review: Mapping[str, Any], entry: Mapping[str, Any],
                        events_by_id: Mapping[str, dict]) -> list[str]:
    """A "returned nothing new" claim needs something that shows it.

    Two recordings of the same path, or a folded head of the same command, are
    the shape of the claim and not its evidence.  The reviewer has to say which
    basis it used and supply it: either both answers, quoted, or the whole of
    one command whose text settles the question by itself.
    """
    if review.get("verdict") != "accepted" or entry["type_id"] not in INCREMENT_TYPES:
        return []
    basis = review.get("increment_basis")
    if basis not in INCREMENT_BASES:
        return ["increment_basis_missing"]
    problems = []
    if not str(review.get("increment_evidence") or "").strip():
        problems.append("increment_evidence_missing")
    cited = [item for item in review.get("quotes") or [] if isinstance(item, Mapping)]
    if basis == "both_results":
        answers = [
            item for item in cited
            if (events_by_id.get(str(item.get("event_id"))) or {}).get("kind") == "tool_result"
        ]
        if len(answers) < 2:
            problems.append("increment_results_not_cited")
    elif not any(_quoted_the_whole_command(events_by_id.get(str(item.get("event_id"))), item)
                 for item in cited):
        problems.append("increment_command_not_complete")
    return problems


def validate_review(review: Mapping[str, Any], entry: Mapping[str, Any],
                     events_by_id: Mapping[str, dict] | None = None) -> list[str]:
    problems = []
    verdict = review.get("verdict")
    if verdict not in VERDICTS:
        problems.append("verdict_invalid")
        return problems
    if verdict == "insufficient":
        return problems        # an unsettled entry needs no affirmative case
    if verdict == "rejected" and review.get("rejection_kind") not in REJECTION_KINDS:
        problems.append("rejection_kind_missing")
    for question in QUESTIONS:
        answer = review.get(question)
        if not isinstance(answer, str) or not answer.strip():
            problems.append(f"question_missing:{question}")
    for name in CHECKS:
        check = review.get(name)
        if not isinstance(check, Mapping) or "passed" not in check or not str(check.get("why") or "").strip():
            problems.append(f"check_missing:{name}")
    if not str(review.get("reason") or "").strip():
        problems.append("reason_missing")
    if events_by_id is not None:
        problems.extend(_increment_problems(review, entry, events_by_id))
    return problems


def finalize(phase1_dir: Path, phase2_dir: Path, phase3_dir: Path) -> dict:
    phase1_dir, phase3_dir = Path(phase1_dir), Path(phase3_dir)
    queue_path = phase3_dir / "review_queue.jsonl"
    if not queue_path.is_file():
        raise ReviewError("WILDCLAW_REVIEW_NOT_PREPARED", f"no queue at {queue_path}")
    entries = [json.loads(line) for line in queue_path.read_text(encoding="utf-8").splitlines() if line.strip()]

    reviews_path = phase3_dir / "reviews.jsonl"
    reviews = []
    if reviews_path.is_file():
        reviews = [json.loads(line) for line in reviews_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    by_queue = {review.get("queue_id"): review for review in reviews}

    unknown = sorted(set(by_queue) - {entry["queue_id"] for entry in entries})
    if unknown:
        raise ReviewError("WILDCLAW_REVIEW_UNKNOWN_ENTRY", f"reviews for entries not in the queue: {unknown}")

    instances: list[dict] = []
    unreviewed: list[str] = []
    refusals: list[dict] = []

    for entry in entries:
        review = by_queue.get(entry["queue_id"])
        if review is None:
            unreviewed.append(entry["queue_id"])
            continue
        events = load_events(packet_dir_for(phase1_dir, entry["run_id"]))
        by_id = {str(event["event_id"]): event for event in events}

        cited = [dict(item) for item in review.get("quotes") or []]
        quote_problems = sorted({
            problem for problem in (verify_quote(by_id, item) for item in cited) if problem
        }) or list(entry["evidence_problems"])
        # A verdict that is not "insufficient" rests on something; an instance
        # with nothing citable can never be one.
        if review.get("verdict") in ("accepted", "rejected") and not cited:
            quote_problems = sorted(set(quote_problems) | {"no_cited_quote"})
        review_problems = validate_review(review, entry, by_id)
        if quote_problems or review_problems:
            refusals.append({
                "queue_id": entry["queue_id"],
                "quote_problems": quote_problems,
                "review_problems": review_problems,
            })
            continue

        verdict = review["verdict"]
        instances.append({
            "instance_id": entry["queue_id"],
            "task_id": entry["task_id"],
            "run_id": entry["run_id"],
            "type_id": entry["type_id"],
            "member_event_ids": entry["member_event_ids"],
            "evidence": entry["evidence"],
            "cited_quotes": cited,
            "source_kind": entry["source_kind"],
            "sources": entry["sources"],
            "detectors": entry["detectors"],
            "limitations": entry["limitations"],
            "category": entry["categories"][0] if entry["categories"] else None,
            "verdict": verdict,
            "rejection_kind": review.get("rejection_kind") if verdict == "rejected" else None,
            "is_negative": verdict == "rejected" and review.get("rejection_kind") in NEGATIVE_KINDS,
            "waste": review.get("waste"),
            "alternative": review.get("alternative"),
            "no_harm": review.get("no_harm"),
            "checks": {name: review.get(name) for name in CHECKS},
            "reason": review.get("reason"),
            "increment_basis": review.get("increment_basis") if verdict == "accepted" else None,
            "increment_evidence": review.get("increment_evidence") if verdict == "accepted" else None,
            "runtime_scope": entry["runtime_scope"],
            "reviewer": REVIEWER,
        })

    runtime = [item for item in instances if item["runtime_scope"] == "runtime"]
    post_hoc = [item for item in instances if item["runtime_scope"] != "runtime"]

    tasks: dict[str, dict] = {}
    for item in runtime:
        task = tasks.setdefault(item["task_id"], {
            "task_id": item["task_id"],
            "packets": [],
            "instances": [],
            "accepted": 0,
            "rejected": 0,
            "insufficient": 0,
            "types": [],
        })
        packet = {"run_id": item["run_id"], "packet": str(packet_dir_for(phase1_dir, item["run_id"]))}
        if packet not in task["packets"]:
            task["packets"].append(packet)
        task["instances"].append(item["instance_id"])
        task[item["verdict"]] += 1
        if item["type_id"] not in task["types"]:
            task["types"].append(item["type_id"])

    for task in tasks.values():
        task["types"] = sorted(task["types"])
        task["packets"].sort(key=lambda packet: packet["run_id"])
        task["reproduction"] = (
            "py tools/redundancy-mining/mining/wildclaw/review_instances.py "
            "--phase1 <PHASE1> --phase2 <PHASE2> --phase3 <PHASE3> --prepare"
        )

    status = "completed" if not unreviewed and not refusals else "incomplete"
    summary = {
        "schema_version": SCHEMA_VERSION,
        "status": status,
        "reviewer": REVIEWER,
        "queue_entries": len(entries),
        "reviewed": len(entries) - len(unreviewed),
        "unreviewed": unreviewed,
        "refused": refusals,
        "instances": len(instances),
        "by_verdict": {verdict: sum(1 for item in instances if item["verdict"] == verdict) for verdict in VERDICTS},
        "runtime_instances": len(runtime),
        "post_hoc_instances": len(post_hoc),
        "post_hoc_types": sorted({item["type_id"] for item in post_hoc}),
        "tasks": len(tasks),
        "hard_negatives": sum(1 for item in instances if item["source_kind"] == MANUAL_NEGATIVE),
        "negatives_confirmed": sum(1 for item in instances if item["is_negative"]),
        "note": (
            "Unreviewed entries and refused citations block completion.  A run "
            "with no hit is not a negative, and an insufficient review is not a "
            "negative either."
        ),
    }

    _write_jsonl(phase3_dir / "instances.jsonl", instances)
    _write_json(phase3_dir / "tasks.json", {"status": status, "tasks": sorted(tasks.values(), key=lambda item: item["task_id"])})
    _write_json(phase3_dir / "review_summary.json", summary)
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--phase1", required=True)
    parser.add_argument("--phase2", required=True)
    parser.add_argument("--phase3", required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare", action="store_true")
    mode.add_argument("--finalize", action="store_true")
    args = parser.parse_args(argv)

    phase1, phase2, phase3 = Path(args.phase1), Path(args.phase2), Path(args.phase3)
    try:
        report = prepare(phase1, phase2, phase3) if args.prepare else finalize(phase1, phase2, phase3)
    except ReviewError as error:
        sys.stderr.write(f"{error.code}: {error}\n")
        return 2
    sys.stdout.write(json.dumps(report, ensure_ascii=False, indent=1, sort_keys=True) + "\n")
    return 0 if report.get("status", "completed") == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
