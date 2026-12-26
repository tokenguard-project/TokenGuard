#!/usr/bin/env python3
"""Evidence gate for the WildClaw phase-two discovery jobs.

load_run accepts only run_ids listed in the frozen handoff allowlist and
re-derives every hash with the phase-one canonical JSON algorithm.
make_text_request renders the semantic event projection for a judge: the full
user request is kept verbatim, images become placeholders (never base64),
outcome keys are refused, and prefixes are cut on record sequence only.
validate_evidence checks that every quote is a verbatim slice of a single
event field and that nothing after a cutoff is referenced. No network here.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import sys
from pathlib import Path

MINING_DIR = Path(__file__).resolve().parents[2] / "mining" / "wildclaw"
if str(MINING_DIR) not in sys.path:
    sys.path.insert(0, str(MINING_DIR))

from packet import FORBIDDEN_PACKET_KEYS, content_sha256  # noqa: E402

PROTOCOL_PATH = Path(__file__).with_name("protocol.md")
PREFIX_CLAIM = ("截止于记录顺序（sequence）边界：只证明序列在此裁剪，"
                "不代表 agent 或检测器实际到达该事件的时刻。")
IMAGE_NOTE = "本请求不包含图片内容，判官不得声称看过它"
REQUIRED_TEXT_FIELDS = ("waste", "alternative", "task_preservation", "mechanism")
REQUIRED_LIST_FIELDS = ("assumptions", "unknowns")

_PAYLOAD_SKIP = {"type", "id", "name", "thinkingSignature"}
_META_ATTRS = ("stopReason", "isError")
_SYSTEM_KEYS = ("type", "cwd", "modelId", "thinkingLevel")
_TEMPLATE_RE = re.compile(r"<!-- template:(\w+) -->\n(.*?)\n<!-- /template:\1 -->", re.S)
_PLACEHOLDER_RE = re.compile(r"\{\{([A-Z_]+)\}\}")
_SCHEMA_SECTIONS = (("discover", "### 4.1 "), ("compare", "### 4.2 "),
                    ("challenge", "### 4.3 "), ("prefix", "### 4.4 "))


class EvidenceError(Exception):
    """Input or evidence contract violation."""


class AllowlistError(EvidenceError):
    """run_id is not an exported member of the frozen allowlist."""


class HashMismatch(EvidenceError):
    """A recomputed hash differs from the recorded one."""


class ContextOverflow(EvidenceError):
    """The request would not fit the channel context with the response reserve."""

    def __init__(self, estimated_tokens: int, limit_tokens: int, reserve_tokens: int):
        self.estimated_tokens = estimated_tokens
        self.limit_tokens = limit_tokens
        self.reserve_tokens = reserve_tokens
        super().__init__(f"context_overflow: estimated {estimated_tokens} tokens + reserve "
                         f"{reserve_tokens} exceeds limit {limit_tokens}")


# --- loading ---------------------------------------------------------------------------


def _read_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _load_jsonl(path: Path) -> list[dict]:
    with open(path, "r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def load_handoff(data) -> dict:
    handoff = _read_json(Path(data) / "handoff.json")
    content = handoff.get("content")
    if not isinstance(content, dict) or content_sha256(content) != handoff.get("content_sha256"):
        raise HashMismatch("handoff.json content_sha256 does not match its content")
    return handoff


def load_run(data, run_id: str, expected_handoff_sha256: str | None = None) -> dict:
    data = Path(data)
    handoff = load_handoff(data)
    if expected_handoff_sha256 and handoff["content_sha256"] != expected_handoff_sha256:
        raise HashMismatch(f"handoff content_sha256 {handoff['content_sha256']} != pinned {expected_handoff_sha256}")
    content = handoff["content"]
    if run_id not in set(content.get("allowlist", [])):
        raise AllowlistError(f"run {run_id} is not in handoff allowlist")
    row = next((r for r in content.get("runs", []) if r.get("run_id") == run_id), None)
    if row is None or row.get("status") != "exported":
        raise AllowlistError(f"run {run_id} has no exported handoff row")
    packet_dir = data / "packets" / run_id
    manifest = _read_json(packet_dir / "manifest.json")
    events = _load_jsonl(packet_dir / "events.jsonl")
    actual = content_sha256(events)
    if manifest.get("content_hash") != actual:
        raise HashMismatch(f"packet {run_id}: manifest content_hash != recomputed events hash")
    if row.get("packet_content_hash") != actual:
        raise HashMismatch(f"packet {run_id}: handoff packet_content_hash != recomputed events hash")
    if manifest.get("run_id") != run_id:
        raise EvidenceError(f"packet {run_id}: manifest names run {manifest.get('run_id')!r}")
    return {
        "run_id": run_id,
        "task_id": manifest.get("task_id") or row.get("task_id"),
        "model": manifest.get("model") or row.get("model"),
        "selection_id": manifest.get("selection_id") or row.get("selection_id"),
        "events": events,
        "manifest": manifest,
        "packet_content_hash": actual,
        "handoff_sha256": handoff["content_sha256"],
    }


# --- rendering ---------------------------------------------------------------------------


def _escape(key: str) -> str:
    return key.replace("~", "~0").replace("/", "~1")


def _leaves(obj, pointer=""):
    if isinstance(obj, dict):
        if set(obj) == {"$media_ref"}:
            yield pointer, obj
            return
        for key, value in obj.items():
            yield from _leaves(value, f"{pointer}/{_escape(str(key))}")
    elif isinstance(obj, list):
        for index, value in enumerate(obj):
            yield from _leaves(value, f"{pointer}/{index}")
    else:
        yield pointer, obj


def _deep_keys(obj, acc=None) -> set:
    acc = set() if acc is None else acc
    if isinstance(obj, dict):
        for key, value in obj.items():
            acc.add(key)
            _deep_keys(value, acc)
    elif isinstance(obj, list):
        for value in obj:
            _deep_keys(value, acc)
    return acc


def _image_placeholder(payload: dict) -> str:
    data = payload.get("data")
    if isinstance(data, dict) and isinstance(data.get("$media_ref"), dict):
        ref = data["$media_ref"]
        desc = f"mime={ref.get('mime')}，base64 长度 {ref.get('length')}，sha256={ref.get('sha256')}"
    elif isinstance(data, str):
        desc = f"mime={payload.get('mimeType')}，base64 长度 {len(data)}（内联）"
    else:
        desc = f"mime={payload.get('mimeType')}，载荷缺失"
    return f"[图片存在：{desc}；{IMAGE_NOTE}]"


def _media_placeholder(ref: dict) -> str:
    return f"[图片存在：mime={ref.get('mime')}，base64 长度 {ref.get('length')}，sha256={ref.get('sha256')}；{IMAGE_NOTE}]"


def render_event(event: dict) -> tuple[str, int]:
    """One event as judge-readable text. Returns (text, image_count)."""
    head = (f"=== 事件 {event['event_id']} | 序号 {event['sequence']} | 类型 {event['kind']} "
            f"| 工具 {event.get('tool_name') or '-'} | 调用 {event.get('call_id') or '-'} ===")
    lines = [head]
    payload = event.get("payload")
    if event["kind"] == "system":
        attrs = [f"{k}={payload[k]}" for k in _SYSTEM_KEYS if isinstance(payload, dict) and k in payload]
        lines.append("属性: " + " ".join(attrs) + "（system 事件仅摘要，不可引用）")
        if event.get("missing"):
            lines.append("缺失: " + ", ".join(event["missing"]))
        return "\n".join(lines), 0

    attrs, blocks, images = [], [], 0
    if isinstance(payload, dict) and payload.get("type") == "image":
        lines.append(_image_placeholder(payload))
        images += 1
    else:
        for pointer, value in _leaves(payload, "/payload"):
            if pointer.count("/") == 2 and pointer.rsplit("/", 1)[-1] in _PAYLOAD_SKIP:
                continue
            if isinstance(value, dict) and "$media_ref" in value:
                lines.append(_media_placeholder(value["$media_ref"]))
                images += 1
            elif isinstance(value, str):
                if value == "":
                    attrs.append(f'{pointer}=""')
                else:
                    blocks.append((pointer, value))
            else:
                attrs.append(f"{pointer}={json.dumps(value, ensure_ascii=False)}")
    meta = event.get("message_meta") or {}
    for key in _META_ATTRS:
        if key in meta:
            attrs.append(f"{key}={json.dumps(meta[key], ensure_ascii=False)}")
    details = meta.get("details")
    if isinstance(details, dict):
        for pointer, value in _leaves(details, "/message_meta/details"):
            if isinstance(value, str) and value != "":
                blocks.append((pointer, value))
            else:
                attrs.append(f"{pointer}={json.dumps(value, ensure_ascii=False)}")
    if attrs:
        lines.append("属性: " + " ".join(attrs))
    if event.get("missing"):
        lines.append("缺失: " + ", ".join(event["missing"]))
    for pointer, value in blocks:
        lines.append(f"<<< {pointer} >>>")
        lines.append(value)
    return "\n".join(lines), images


def select_events(events: list[dict], cutoff: int | None = None) -> list[dict]:
    if cutoff is None:
        return list(events)
    return [e for e in events if e["sequence"] <= cutoff]


def make_text_request(run: dict, cutoff: int | None = None) -> dict:
    """Judge-visible text for one run, optionally cut at a sequence number."""
    events = select_events(run["events"], cutoff)
    leaked = _deep_keys(events) & FORBIDDEN_PACKET_KEYS
    if leaked:
        raise EvidenceError(f"outcome keys leaked into judge events: {sorted(leaked)}")
    rendered, constraints, images = [], [], 0
    for event in events:
        text, count = render_event(event)
        rendered.append(text)
        images += count
        if event["kind"] == "user":
            constraints.append(text)
    return {
        "run_id": run["run_id"],
        "task_id": run.get("task_id"),
        "agent_model": run.get("model"),
        "boundary": "sequence",
        "cutoff_sequence": cutoff,
        "boundary_claim": PREFIX_CLAIM if cutoff is not None else None,
        "event_count": len(events),
        "image_count": images,
        "event_ids": [e["event_id"] for e in events],
        "task_constraints": "\n\n".join(constraints) or "（本运行没有用户消息）",
        "events_text": "\n\n".join(rendered),
    }


def request_hash(request: dict) -> str:
    return content_sha256(request)


# --- evidence validation ---------------------------------------------------------------


def resolve_pointer(obj, pointer: str):
    if pointer == "":
        return obj
    if not pointer.startswith("/"):
        raise KeyError(pointer)
    current = obj
    for token in pointer[1:].split("/"):
        token = token.replace("~1", "/").replace("~0", "~")
        if isinstance(current, dict):
            current = current[token]
        elif isinstance(current, list):
            current = current[int(token)]
        else:
            raise KeyError(pointer)
    return current


def index_events(events: list[dict]) -> dict:
    return {e["event_id"]: e for e in events}


def validate_quote(item, events_by_id: dict, cutoff: int | None = None) -> list[str]:
    """Verbatim check of one evidence item; backfills offsets and raw locators."""
    if not isinstance(item, dict):
        return ["evidence item is not an object"]
    event_id, pointer, quote = item.get("event_id"), item.get("json_pointer"), item.get("quote")
    event = events_by_id.get(event_id)
    if event is None:
        return [f"evidence event {event_id!r} not in run"]
    errors = []
    if cutoff is not None and event["sequence"] > cutoff:
        errors.append(f"evidence event {event_id} sequence {event['sequence']} is after cutoff {cutoff}")
    if event["kind"] == "system":
        errors.append(f"system event {event_id} is summary-only and cannot be quoted")
        return errors
    if not isinstance(quote, str) or quote == "":
        errors.append(f"quote for event {event_id} must be a non-empty string")
        return errors
    try:
        target = resolve_pointer(event, pointer if isinstance(pointer, str) else "")
    except (KeyError, ValueError, IndexError, TypeError):
        errors.append(f"json_pointer {pointer!r} does not resolve in event {event_id}")
        return errors
    if not isinstance(target, str):
        errors.append(f"json_pointer {pointer!r} in event {event_id} is not a string field")
        return errors
    start, end = item.get("start"), item.get("end")
    if start is not None or end is not None:
        if not isinstance(start, int) or not isinstance(end, int) or target[start:end] != quote:
            errors.append(f"quote does not match target at offsets start={start} end={end} in event {event_id}")
            return errors
    else:
        position = target.find(quote)
        if position < 0:
            errors.append(f"quote not found verbatim at {pointer} in event {event_id}")
            return errors
        item["start"], item["end"] = position, position + len(quote)
        item["occurrences"] = target.count(quote)
    item["source_line"] = event.get("source_line")
    item["raw_json_pointer"] = event.get("json_pointer")
    return errors


def validate_evidence(card: dict, events: list[dict], cutoff: int | None = None) -> list[str]:
    """Members exist (and precede the cutoff), every quote is verbatim, and at
    least one quote sits inside the members. Returns the error list."""
    errors = []
    by_id = index_events(events)
    members = card.get("member_event_ids")
    if not isinstance(members, list) or not members:
        errors.append("member_event_ids must be a non-empty list")
        members = []
    for member in members:
        event = by_id.get(member)
        if event is None:
            errors.append(f"member event {member!r} not in run")
        elif cutoff is not None and event["sequence"] > cutoff:
            errors.append(f"member event {member} sequence {event['sequence']} is after cutoff {cutoff}")
    items = card.get("evidence")
    if not isinstance(items, list) or not items:
        errors.append("evidence must be a non-empty list")
        return errors
    for item in items:
        errors.extend(validate_quote(item, by_id, cutoff))
    if members and not any(isinstance(i, dict) and i.get("event_id") in set(members) for i in items):
        errors.append("no evidence quote falls inside member_event_ids")
    return errors


def validate_candidate(card, events: list[dict], cutoff: int | None = None) -> list[str]:
    """Discovery card contract: required answers, lists, evidence. A candidate
    that depends on image content is abstained, not rejected."""
    if not isinstance(card, dict):
        return ["candidate is not an object"]
    errors = []
    for key in REQUIRED_TEXT_FIELDS:
        if not isinstance(card.get(key), str) or not card[key].strip():
            errors.append(f"{key} must be a non-empty string")
    for key in REQUIRED_LIST_FIELDS:
        if not isinstance(card.get(key), list):
            errors.append(f"{key} must be a list")
    errors.extend(validate_evidence(card, events, cutoff))
    if not errors and card.get("visual_dependency") is True:
        card["status"] = "abstained"
        card["reason"] = "visual_dependency"
    return errors


# --- context budget ---------------------------------------------------------------------


def estimate_tokens(text: str, chars_per_token: float = 2.5) -> int:
    return math.ceil(len(text) / chars_per_token)


def check_context(text: str, config: dict) -> int:
    """Estimated input tokens, or ContextOverflow when input + reserve exceeds the limit."""
    estimated = estimate_tokens(text, float(config.get("chars_per_token", 2.5)))
    limit = int(config["context_limit_tokens"])
    reserve = int(config.get("max_tokens", 0))
    if estimated + reserve > limit:
        raise ContextOverflow(estimated, limit, reserve)
    return estimated


# --- protocol ---------------------------------------------------------------------------


def _section(text: str, heading_prefix: str) -> str:
    out, level, active = [], None, False
    for line in text.split("\n"):
        if not active and line.startswith(heading_prefix):
            active, level = True, len(line) - len(line.lstrip("#"))
            continue
        if active and line.startswith("#") and (len(line) - len(line.lstrip("#"))) <= level:
            break
        if active:
            out.append(line)
    return "\n".join(out).strip()


def _json_block(section: str) -> str:
    match = re.search(r"```json\n(.*?)\n```", section, re.S)
    return match.group(1) if match else ""


def load_protocol(path=PROTOCOL_PATH) -> dict:
    """Templates, shared sections and the LF-normalised sha256 of protocol.md."""
    raw = Path(path).read_bytes().replace(b"\r\n", b"\n")
    text = raw.decode("utf-8")
    templates = {m.group(1): m.group(2) for m in _TEMPLATE_RE.finditer(text)}
    return {
        "path": str(path),
        "hash": hashlib.sha256(raw).hexdigest(),
        "templates": templates,
        "work_definition": _section(text, "## 2. "),
        "quote_rules": _section(text, "## 3. "),
        "schemas": {kind: _json_block(_section(text, prefix)) for kind, prefix in _SCHEMA_SECTIONS},
    }


def build_prompt(kind: str, protocol: dict, **fields) -> str:
    template = protocol["templates"][kind]
    values = dict(fields)
    values.setdefault("WORK_DEFINITION", protocol["work_definition"])
    values.setdefault("QUOTE_RULES", protocol["quote_rules"])
    if kind in protocol["schemas"]:
        values.setdefault("OUTPUT_SCHEMA", "```json\n" + protocol["schemas"][kind] + "\n```")
    missing = []

    def substitute(match):
        name = match.group(1)
        if name not in values:
            missing.append(name)
            return match.group(0)
        return str(values[name])

    text = _PLACEHOLDER_RE.sub(substitute, template)
    if missing:
        raise EvidenceError(f"unfilled placeholders in {kind} template: {sorted(set(missing))}")
    return text
