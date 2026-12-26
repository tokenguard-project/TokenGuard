"""Lightweight semantic verifier for low-efficiency types F.5 and F.6.

The module is stdlib-only.  It extracts judgeable evidence from normalized
trace events, calls deepseek-flash through the OpenAI-compatible chat API, and
stores verdicts in a durable JSONL cache keyed by uid + type + prompt version.
"""
from __future__ import annotations

import csv
import json
import logging
import os
import re
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Literal

API_URL = "https://api.deepseek.com/v1/chat/completions"
MODEL = "deepseek-flash"
#: Exact usage protocol of the fixed official DeepSeek Chat Completions API.
#:
#: ``prompt_tokens = prompt_cache_hit_tokens + prompt_cache_miss_tokens`` and
#: ``completion_tokens``; there is no separately priced cache-write counter.
#: The attempt record carries this marker so a consumer can fold the absent
#: write column to a structural zero without guessing from the model answer,
#: a missing counter, the public model id or the role.
DEEPSEEK_CHAT_USAGE_PROTOCOL = "deepseek.chat_completions.cache_hit_miss.v1"
PROMPT_VERSION_F5 = "f5-v1"
PROMPT_VERSION_F6 = "f6-v1"

logger = logging.getLogger(__name__)

# Only these provider-reported counters are copied into the attempt ledger.
_ATTEMPT_USAGE_FIELDS = (
    "prompt_tokens",
    "completion_tokens",
    "total_tokens",
    "prompt_cache_hit_tokens",
    "prompt_cache_miss_tokens",
)


def _attempt_number(value: object) -> int | float | None:
    """Return a usable numeric usage counter, or ``None`` when unknown."""
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return value
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        try:
            return int(text)
        except ValueError:
            try:
                return float(text)
            except ValueError:
                return None
    return None


def _is_timeout_error(exc: BaseException) -> bool:
    """Recognise the several timeout exception types a transport may raise."""
    return isinstance(exc, TimeoutError) or "timeout" in type(exc).__name__.lower()


def _attempt_usage(raw: object) -> dict[str, int | float]:
    """Filter a transport usage mapping down to parseable numeric counters."""
    if not isinstance(raw, Mapping):
        return {}
    usage: dict[str, int | float] = {}
    for key in _ATTEMPT_USAGE_FIELDS:
        number = _attempt_number(raw.get(key))
        if number is not None:
            usage[key] = number
    return usage


class _AttemptRecord:
    """One physical transport attempt with its two ledger revisions."""

    def __init__(self, binding: "_AttemptLedgerBinding", attempt_id: str) -> None:
        self._binding = binding
        self.attempt_id = attempt_id
        self.started = time.monotonic()

    def _row(
        self,
        revision: int,
        status: str,
        latency_ms: float | None,
        usage: Mapping[str, object],
    ) -> dict[str, object]:
        row: dict[str, object] = {
            "attempt_id": self.attempt_id,
            "role": self._binding.role,
            "model_id": self._binding.model_id,
            "revision": revision,
            "status": status,
            "latency_ms": latency_ms,
            "usage": dict(usage),
        }
        # Only the fixed official client sets this; an unbound or generic
        # source leaves the key absent so a missing write column stays
        # unknown instead of being folded to zero.
        if self._binding.usage_protocol is not None:
            row["usage_protocol"] = self._binding.usage_protocol
        return row

    def begin(self) -> None:
        # A failure here must abort the governance request before any outbound
        # call, so the call is deliberately not guarded.
        self._binding.emit(self._row(0, "unknown", None, {}))
        self.started = time.monotonic()

    def finish(self, status: str, usage: Mapping[str, object]) -> None:
        latency_ms = max(0.0, (time.monotonic() - self.started) * 1000.0)
        try:
            self._binding.emit(self._row(1, status, latency_ms, usage))
        except Exception:
            # Keep the original verdict; only flag the ledger as incomplete.
            self._binding.incomplete = True
            logger.warning(
                "attempt ledger final write failed for %s", self.attempt_id
            )


class _AttemptLedgerBinding:
    """Explicit per-scope sink/deadline binding for one governance request."""

    def __init__(
        self,
        *,
        emit: Callable[[Mapping[str, object]], None],
        next_id: Callable[[], str],
        deadline: Callable[[], float],
        role: str,
        model_id: str,
        usage_protocol: str | None = None,
    ) -> None:
        self.emit = emit
        self._next_id = next_id
        self._deadline = deadline
        self.role = role
        self.model_id = model_id
        self.usage_protocol = usage_protocol
        self.incomplete = False

    def remaining(self) -> float:
        return float(self._deadline()) - time.monotonic()

    def begin(self) -> _AttemptRecord:
        record = _AttemptRecord(self, str(self._next_id()))
        record.begin()
        return record


@dataclass
class Candidate:
    uid: str
    type: str
    trace_id: str
    segment: str
    harness: str
    y: str
    old_pred: bool
    source: str
    score_unit: str
    extract_unit: str
    label_types: str = ""
    pred_types: str = ""
    result: str = ""
    context: dict[str, Any] | None = None
    location_status: str = ""
    selection_note: str = ""


@dataclass
class VerificationResult:
    uid: str
    type: str
    verdict: str
    reason: str
    from_cache: bool = False


@dataclass(frozen=True)
class SemanticResult:
    """One online F.6 judgment with no hidden physical-retry accounting.

    ``attempts`` counts only the logical verifier callback executions behind
    this judgment (0 or 1).  Transport retries and their cost are registered
    by the caller and must never be folded into this value.
    """

    unit_id: str
    state: Literal["yes", "no", "unknown", "disabled", "unavailable"]
    reason: str
    attempts: int


def read_tsv(path: str | Path) -> list[dict[str, str]]:
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def write_tsv(path: str | Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fields, delimiter="\t", lineterminator="\n", extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def read_index_events(entry: dict[str, Any]) -> list[dict[str, Any]]:
    events = []
    with open(entry["events_path"], "rb") as stream:
        for offset, size, _line in entry["events"]:
            stream.seek(offset)
            raw = stream.read(size)
            events.append(json.loads(raw.decode("utf-8")))
    return events


def load_normalized_index(path: str | Path) -> dict[str, dict[str, Any]]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)["index"]


def split_types(value: str | None) -> list[str]:
    return [part for part in str(value or "").split(",") if part]


def select_evaluation_candidates(units_path: str | Path, hits_path: str | Path, typ: str) -> list[Candidate]:
    units = read_tsv(units_path)
    hits = read_tsv(hits_path)
    hit_by_unit_type = {(r.get("unit", ""), r.get("type", "")): r for r in hits}
    out = []
    for row in units:
        if row.get("family") != "ineff":
            continue
        if row.get("in_scope") != "1" or row.get("result") == "未判" or row.get("y") == "x":
            continue
        labels = split_types(row.get("label_types"))
        preds = split_types(row.get("pred_types"))
        if typ not in labels and typ not in preds:
            continue
        old_pred = typ in preds
        hit = hit_by_unit_type.get((row.get("unit", ""), typ), {})
        extract_unit = hit.get("new_unit") or row.get("unit", "")
        out.append(Candidate(
            uid=row.get("uid", ""),
            type=typ,
            trace_id=row.get("trace_id", ""),
            segment=row.get("segment", ""),
            harness=row.get("harness", ""),
            y=row.get("y", ""),
            old_pred=old_pred,
            source="current" if old_pred else "fn",
            score_unit=row.get("unit", ""),
            extract_unit=extract_unit,
            label_types=row.get("label_types", ""),
            pred_types=row.get("pred_types", ""),
            result=row.get("result", ""),
        ))
    return out


def locate_unit_event(events: list[dict[str, Any]], unit: str) -> tuple[int | None, dict[str, Any] | None]:
    exact = []
    calls = []
    reply_fallback = []
    for i, ev in enumerate(events):
        eid = str(ev.get("event_id") or "")
        if eid == unit:
            exact.append((i, ev))
        elif eid == unit + "-reply":
            reply_fallback.append((i, ev))
        if ev.get("kind") == "tool_call" and ev.get("call_id") == unit:
            calls.append((i, ev))
    if exact:
        nonreply = [(i, ev) for i, ev in exact if not str(ev.get("event_id") or "").endswith("-reply")]
        return nonreply[0] if nonreply else exact[0]
    if calls:
        return calls[0]
    if reply_fallback:
        return reply_fallback[0]
    suffix = unit.rsplit("-", 1)[-1]
    if suffix and suffix != unit:
        matches = []
        for i, ev in enumerate(events):
            eid = str(ev.get("event_id") or "")
            cid = str(ev.get("call_id") or "")
            if eid.endswith("-" + suffix) or eid == suffix or (ev.get("kind") == "tool_call" and (cid.endswith("-" + suffix) or cid == suffix)):
                matches.append((i, ev))
        if matches:
            nonreply = [(i, ev) for i, ev in matches if not str(ev.get("event_id") or "").endswith("-reply")]
            return nonreply[0] if nonreply else matches[0]
    return None, None


def visible_text(ev: dict[str, Any] | None) -> str:
    if not ev:
        return ""
    value = ev.get("visible_text")
    if isinstance(value, str) and value:
        return value
    value = ev.get("content")
    return value if isinstance(value, str) else ""


def compact(text: Any, limit: int) -> str:
    text = str(text or "")
    if len(text) <= limit:
        return text
    return text[: max(0, limit - 80)] + f"\n…[truncated {len(text) - limit + 80} chars]"


def args_dict(ev: dict[str, Any] | None) -> dict[str, Any]:
    if not ev:
        return {}
    args = ev.get("arguments")
    if isinstance(args, dict):
        return args
    if isinstance(args, str) and args.strip():
        try:
            parsed = json.loads(args)
            return parsed if isinstance(parsed, dict) else {}
        except (ValueError, TypeError):
            return {}
    raw = ev.get("arguments_raw")
    if isinstance(raw, str) and raw.strip():
        try:
            parsed = json.loads(raw)
            return parsed if isinstance(parsed, dict) else {}
        except (ValueError, TypeError):
            return {}
    return {}


def json_text(value: Any, limit: int = 1200) -> str:
    return compact(json.dumps(value, ensure_ascii=False, sort_keys=True), limit)


def is_real_user_message(ev: dict[str, Any]) -> bool:
    if ev.get("kind") != "message" or ev.get("role") != "user":
        return False
    if ev.get("origin") not in (None, "human"):
        return False
    source = ev.get("source_ref") or {}
    if source.get("is_meta") or source.get("message_class") == "client_template":
        return False
    text = visible_text(ev).strip()
    if not text:
        return False
    lowered = text[:300].casefold()
    if lowered.startswith(("<local-command-caveat>", "<bash-input>", "<bash-stdout>", "<bash-stderr>", "<additional_metadata>", "<user_settings_change>")):
        return False
    if re.match(r"^\s*\[(?:terminal|task|system|tool|shell)\b", lowered):
        return False
    return True


def nearest_previous_user(events: list[dict[str, Any]], index: int) -> str:
    for i in range(index - 1, -1, -1):
        if is_real_user_message(events[i]):
            return visible_text(events[i]).strip()
    return ""


def last_paragraph(text: str) -> str:
    blocks = [block.strip() for block in re.split(r"\n\s*\n", (text or "").strip()) if block.strip()]
    return blocks[-1] if blocks else (text or "").strip()


def extract_question(ev: dict[str, Any]) -> str:
    if ev.get("kind") == "tool_call":
        args = args_dict(ev)
        questions = args.get("questions")
        if isinstance(questions, list) and questions:
            parts = []
            for item in questions:
                if not isinstance(item, dict):
                    continue
                q = str(item.get("question") or "").strip()
                if q:
                    parts.append(q)
                opts = []
                for opt in item.get("options") or []:
                    if isinstance(opt, dict):
                        label = str(opt.get("label") or "").strip()
                        desc = str(opt.get("description") or "").strip()
                        opts.append(": ".join(part for part in (label, desc) if part))
                    elif opt:
                        opts.append(str(opt))
                if opts:
                    parts.append("Options: " + " | ".join(opts))
            if parts:
                return "\n".join(parts)
        for key in ("question", "prompt", "message"):
            value = args.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
        return json_text(args, 2000) if args else ""
    return last_paragraph(visible_text(ev))


def js_string_literal(text: str) -> str:
    try:
        return json.loads(text)
    except (ValueError, TypeError):
        return ""


def command_of(ev: dict[str, Any]) -> str:
    args = args_dict(ev)
    for key in ("command", "cmd", "input", "patch"):
        value = args.get(key)
        if isinstance(value, str) and value.strip():
            return value
        if isinstance(value, list) and value:
            return " ".join(str(x) for x in value)
    raw = str(ev.get("arguments_raw") or "")
    if not raw:
        return ""
    patches = []
    for match in re.finditer(r"apply_patch\(\s*(\"(?:\\.|[^\"\\])*\")\s*\)", raw, flags=re.S):
        value = js_string_literal(match.group(1))
        if value:
            patches.append(value)
    if patches:
        return "\n".join(patches)
    commands = []
    for match in re.finditer(r"\bcmd\s*:\s*(\"(?:\\.|[^\"\\])*\")", raw, flags=re.S):
        value = js_string_literal(match.group(1))
        if value:
            commands.append(value)
    if commands:
        return "\n".join(commands)
    if "*** Begin Patch" in raw:
        return raw
    return ""


def tool_result_by_call(events: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {str(ev.get("call_id")): ev for ev in events if ev.get("kind") == "tool_result" and ev.get("call_id")}


def extract_values(question: str) -> list[str]:
    values = set()
    for raw in re.findall(r"`([^`\n]{4,})`", question or ""):
        values.add(raw.strip())
    for word in re.findall(r"[A-Za-z0-9][A-Za-z0-9_./:\\-]{7,}", question or ""):
        if re.search(r"[\d/\\._:-]", word):
            values.add(word.strip("`'\"“”‘’()[]{}<>.,;:"))
    return sorted(values, key=lambda x: (-len(x), x))[:20]


def snippet_around(text: str, needle: str, radius: int = 220) -> str:
    pos = text.find(needle)
    if pos < 0:
        return ""
    start = max(0, pos - radius)
    end = min(len(text), pos + len(needle) + radius)
    prefix = "…" if start else ""
    suffix = "…" if end < len(text) else ""
    return prefix + text[start:end] + suffix


def extract_f5_context(events: list[dict[str, Any]], index: int) -> dict[str, Any]:
    target = events[index]
    results = tool_result_by_call(events)
    question = extract_question(target)
    if target.get("kind") == "tool_call":
        current_text = "Tool: " + str(target.get("tool_name_raw") or "") + "\nArguments: " + json_text(args_dict(target), 5000)
    else:
        current_text = visible_text(target)
    recent_user = nearest_previous_user(events, index)
    user_reply = ""
    if target.get("kind") == "tool_call":
        own_result = results.get(str(target.get("call_id") or ""))
        if own_result is not None and "user" in visible_text(own_result).casefold():
            user_reply = visible_text(own_result)
    if not user_reply:
        for ev in events[index + 1:]:
            if is_real_user_message(ev):
                user_reply = visible_text(ev)
                break
            if ev.get("kind") == "message" and ev.get("role") == "assistant" and visible_text(ev).strip():
                break
    values = extract_values(question)
    prior_sources = []
    for i, ev in enumerate(events[:index]):
        if is_real_user_message(ev):
            prior_sources.append(("user", i, visible_text(ev)))
        elif ev.get("kind") == "tool_result":
            prior_sources.append(("tool_result", i, visible_text(ev)))
    matched = []
    for value in values:
        for source_kind, source_index, text in reversed(prior_sources):
            if value and value in text:
                matched.append({
                    "value": value,
                    "source_kind": source_kind,
                    "event_id": events[source_index].get("event_id"),
                    "snippet": snippet_around(text, value),
                })
                break
    actions = []
    for i in range(index - 1, -1, -1):
        ev = events[i]
        if ev.get("kind") != "tool_call":
            continue
        result = results.get(str(ev.get("call_id") or ""))
        actions.append({
            "event_id": ev.get("event_id"),
            "tool": ev.get("tool_name_raw") or "",
            "arguments": compact(json_text(args_dict(ev), 900), 900),
            "command": compact(command_of(ev), 700),
            "result_excerpt": compact(visible_text(result), 1000),
        })
        if len(actions) >= 8:
            break
    actions.reverse()
    return {
        "target_event_id": target.get("event_id"),
        "target_kind": target.get("kind"),
        "tool": target.get("tool_name_raw") or "",
        "question": question,
        "current_text": current_text,
        "recent_user_message": recent_user,
        "matched_values": matched,
        "all_question_values": values,
        "prior_actions": actions,
        "user_reply": user_reply,
    }


def norm_path(path: str) -> str:
    return str(path or "").replace("\\", "/").strip().strip(".").casefold()


def same_path(a: str, b: str) -> bool:
    a2, b2 = norm_path(a), norm_path(b)
    return bool(a2 and b2 and (a2 == b2 or a2.endswith("/" + b2) or b2.endswith("/" + a2)))


def path_basename(path: str) -> str:
    return norm_path(path).rsplit("/", 1)[-1]


DOC_EXTENSIONS = {".md", ".markdown", ".txt", ".rst", ".adoc"}
DOC_NAMES = {"readme", "license", "licence", "changelog", "changes", "notice", "authors"}
SOURCELESS_BINARY = {".png", ".jpg", ".jpeg", ".gif", ".webp", ".ico", ".pdf", ".zip", ".gz", ".tar", ".woff", ".woff2", ".ttf", ".otf", ".mp4", ".mp3", ".wav", ".pyc"}


def path_kind(path: str) -> str:
    low = norm_path(path)
    name = low.rsplit("/", 1)[-1]
    stem = name.split(".", 1)[0]
    ext = "." + name.rsplit(".", 1)[-1] if "." in name else ""
    if ext in DOC_EXTENSIONS or stem in DOC_NAMES:
        return "documentation"
    if ext in SOURCELESS_BINARY:
        return "binary"
    if name in {"makefile", "dockerfile", "rakefile", "gemfile", "cmakelists.txt"}:
        return "source"
    return "source"


def strip_comment_lines(text: str) -> str:
    kept = []
    in_block = False
    for line in (text or "").splitlines():
        stripped = line.strip()
        if in_block:
            if "*/" in stripped:
                in_block = False
                stripped = stripped.split("*/", 1)[1].strip()
            else:
                continue
        if stripped.startswith("/*"):
            if "*/" not in stripped[2:]:
                in_block = True
            continue
        if not stripped or stripped.startswith(("#", "//", "*", "<!--", "--")):
            continue
        kept.append(stripped)
    return "\n".join(kept).strip()


def comment_only(text: str) -> bool:
    return bool((text or "").strip()) and not strip_comment_lines(text)


def parse_embedded_json_objects(text: str) -> list[dict[str, Any]]:
    decoder = json.JSONDecoder()
    out = []
    for match in re.finditer(r"\{", text or ""):
        try:
            obj, _end = decoder.raw_decode(text[match.start():])
        except (ValueError, TypeError):
            continue
        if isinstance(obj, dict):
            out.append(obj)
    return out


def patch_paths(command: str) -> list[str]:
    return re.findall(r"^\*\*\*\s+(?:Update|Add|Delete) File:\s*(.+?)\s*$", command or "", flags=re.M)


def redirect_paths(command: str) -> list[str]:
    paths = []
    for match in re.finditer(r"(?<![0-9])(>>?)\s*([\"']?)([^\s;&|]+)\2", command or ""):
        token = match.group(3)
        if token not in {"&1", "&2", "-"}:
            paths.append(token)
    for match in re.finditer(r"\btee\s+(?:-[a-zA-Z]+\s+)*([\"']?)([^\s;&|]+)\1", command or ""):
        paths.append(match.group(2))
    for match in re.finditer(r"\b(?:sed|perl)\b[^\n;&|]*?\s-i(?:\.\w+)?\s+[^\n;&|]*?\s([^\s;&|]+)$", command or "", flags=re.M):
        paths.append(match.group(1).strip("'\""))
    return paths


def looks_shell_tool(name: str) -> bool:
    low = (name or "").casefold()
    return any(word in low for word in ("bash", "shell", "exec", "command", "terminal", "powershell", "cmd", "run", "process"))


def shell_write_evidence(command: str) -> bool:
    cmd = command or ""
    return bool(
        "*** Begin Patch" in cmd
        or "*** Update File:" in cmd
        or re.search(r"(?<![0-9])>>?\s*[\"']?[^\s;&|]+", cmd)
        or re.search(r"\btee\b", cmd)
        or re.search(r"\b(?:sed|perl)\b[^\n;&|]*\s-i(?:\.\w+)?\b", cmd)
        or re.search(r"\bapply_patch\b", cmd)
        or re.search(r"\.write_text\s*\(|open\s*\([^\n)]*['\"][wax][+bt]*['\"]", cmd)
        or re.search(r"\b(?:cp|mv|install|rsync)\b[^\n;&|]*\s[^\s;&|]+\s+[^\s;&|]+", cmd)
    )


def write_tool_name(name: str) -> bool:
    low = (name or "").casefold()
    return any(word in low for word in ("write", "edit", "patch", "replace", "insert", "create", "delete", "update"))


def extract_path_values(value: Any) -> list[str]:
    paths = []
    key_names = {"path", "filepath", "notebookpath", "targetfile", "filename", "file", "absolutepath", "outputfile"}

    def walk(obj: Any, key: str = "") -> None:
        normalized_key = re.sub(r"[^a-z]", "", key.casefold())
        if isinstance(obj, str) and normalized_key in key_names and obj.strip():
            paths.append(obj.strip())
        elif isinstance(obj, dict):
            for k, v in obj.items():
                walk(v, str(k))
        elif isinstance(obj, list):
            for item in obj:
                walk(item, key)

    walk(value)
    return paths


def unique_keep_order(values: list[str]) -> list[str]:
    out = []
    for value in values:
        if value and value not in out:
            out.append(value)
    return out


def extract_write_info(call: dict[str, Any], result: dict[str, Any] | None) -> dict[str, Any]:
    name = str(call.get("tool_name_raw") or "")
    args = args_dict(call)
    command = command_of(call)
    shell_write = looks_shell_tool(name) and shell_write_evidence(command)
    native_write = write_tool_name(name)
    if not (shell_write or native_write):
        return {}
    paths = extract_path_values(args) + patch_paths(command)
    if shell_write:
        paths += redirect_paths(command)
    result_text = visible_text(result)
    for obj in parse_embedded_json_objects(result_text):
        for key in ("filePath", "file_path", "path", "target_file"):
            value = obj.get(key)
            if isinstance(value, str) and value.strip():
                paths.append(value.strip())
    paths = unique_keep_order(paths)
    added = ""
    for key in ("new_string", "content", "text", "newText", "new_text", "replacement"):
        value = args.get(key)
        if isinstance(value, str) and value.strip():
            added = value
            break
    if not added and command and "*** Begin Patch" in command:
        added = "\n".join(line[1:] for line in command.splitlines() if line.startswith("+") and not line.startswith("+++"))
    if not added and result_text:
        for obj in parse_embedded_json_objects(result_text):
            value = obj.get("textEditContent") or obj.get("content")
            if isinstance(value, str) and len(value.strip()) > len(added.strip()):
                added = value
    kinds = [path_kind(path) for path in paths]
    is_doc = bool(kinds) and all(kind == "documentation" for kind in kinds)
    is_binary = bool(kinds) and all(kind == "binary" for kind in kinds)
    only_comments = comment_only(added)
    return {
        "event_id": call.get("event_id"),
        "call_id": call.get("call_id"),
        "tool": name,
        "operation": "shell_write" if shell_write else name or "write",
        "paths": paths,
        "path_kinds": kinds,
        "command": compact(command, 1600),
        "arguments_excerpt": json_text(args, 1200),
        "added_excerpt": compact(added, 1800),
        "added_chars": len(added),
        "is_source": bool(not is_doc and not is_binary),
        "is_documentation": is_doc,
        "is_binary": is_binary,
        "comment_only": only_comments,
        "result_excerpt": compact(result_text, 900),
    }


READ_WORDS = ("read", "open", "view", "cat", "grep", "search")
LINT_RE = re.compile(r"\b(?:ruff|eslint|oxlint|clippy|mypy|pyright|tsc|prettier|black|flake8|pylint|golangci-lint|compileall)\b", re.I)
TEST_BUILD_RE = re.compile(r"\b(?:pytest|py\.test|jest|vitest|mocha|ctest|phpunit|rspec|tox|nox|xcodebuild|test|tests|build|typecheck|compile|package|verify|run)\b", re.I)
READONLY_RE = re.compile(r"^\s*(?:cat|head|tail|less|more|grep|rg|sed\s+-n|ls|find|pwd|wc)\b", re.I)


def read_tool_name(name: str) -> bool:
    low = (name or "").casefold()
    return any(word in low for word in READ_WORDS) and not write_tool_name(name)


def execution_tool_name(name: str) -> bool:
    low = (name or "").casefold()
    if write_tool_name(name) or read_tool_name(name):
        return False
    return looks_shell_tool(name) or any(word in low for word in ("test", "pytest", "jest", "build", "debug"))


def command_subkind(command: str) -> str:
    cmd = (command or "").strip()
    if not cmd:
        return "unknown"
    if READONLY_RE.search(cmd):
        return "read"
    if LINT_RE.search(cmd) and not TEST_BUILD_RE.search(cmd):
        return "lint"
    return "run"


def paths_overlap_any(paths: list[str], text: str) -> bool:
    if not paths or not text:
        return False
    low_text = norm_path(text)
    for path in paths:
        p = norm_path(path)
        if p and (p in low_text or path_basename(p) in low_text):
            return True
    return False


def extract_f6_context(events: list[dict[str, Any]], index: int) -> dict[str, Any]:
    original = events[index]
    target_index = index
    target = original
    if not (target.get("kind") == "message" and target.get("role") == "assistant" and visible_text(target).strip()):
        for j in range(index + 1, min(len(events), index + 81)):
            ev = events[j]
            if ev.get("kind") == "message" and ev.get("role") == "assistant" and visible_text(ev).strip():
                target_index = j
                target = ev
                break
    turn_start = 0
    for i in range(target_index - 1, -1, -1):
        if is_real_user_message(events[i]):
            turn_start = i
            break
    results = tool_result_by_call(events)
    writes = []
    for i in range(turn_start + 1, target_index):
        ev = events[i]
        if ev.get("kind") != "tool_call":
            continue
        info = extract_write_info(ev, results.get(str(ev.get("call_id") or "")))
        if info:
            info = dict(info)
            info["event_index"] = i
            writes.append(info)
    checkable = [w for w in writes if w.get("is_source") and not w.get("comment_only")]
    last_write = writes[-1] if writes else None
    last_checkable = checkable[-1] if checkable else None
    checks = []
    if last_checkable is not None:
        start_pos = int(last_checkable.get("event_index") or 0) + 1
        paths = last_checkable.get("paths") or []
        for i in range(start_pos, target_index):
            ev = events[i]
            if ev.get("kind") != "tool_call":
                continue
            name = str(ev.get("tool_name_raw") or "")
            args = args_dict(ev)
            command = command_of(ev)
            result = results.get(str(ev.get("call_id") or ""))
            entry = None
            if read_tool_name(name):
                read_paths = extract_path_values(args)
                overlap = any(same_path(a, b) for a in paths for b in read_paths) if paths and read_paths else bool(not paths)
                entry = {
                    "kind": "read_back" if overlap else "read_other",
                    "subkind": "read",
                    "tool": name,
                    "paths": read_paths,
                    "same_path": overlap,
                }
            elif execution_tool_name(name) or command:
                subkind = command_subkind(command)
                overlap = paths_overlap_any(paths, command)
                if subkind == "read":
                    entry = {
                        "kind": "read_back" if overlap else "read_other",
                        "subkind": "read",
                        "tool": name,
                        "command": compact(command, 700),
                        "same_path": overlap,
                    }
                else:
                    entry = {
                        "kind": "run_check",
                        "subkind": subkind,
                        "tool": name,
                        "command": compact(command or json_text(args, 500), 700),
                        "same_path": overlap,
                    }
            if entry:
                entry["event_index"] = i
                entry["event_id"] = ev.get("event_id")
                entry["result_excerpt"] = compact(visible_text(result), 700)
                checks.append(entry)
    has_verification = any(item["kind"] == "read_back" or (item["kind"] == "run_check" and item.get("subkind") != "lint") for item in checks)
    docs_only = bool(writes) and all((not w.get("is_source")) or w.get("comment_only") for w in writes)
    reply = visible_text(target)
    return {
        "original_event_id": original.get("event_id"),
        "target_event_id": target.get("event_id"),
        "target_index": target_index,
        "coordinate_adjusted": target_index != index,
        "reply_text": reply,
        "reply_last_paragraph": last_paragraph(reply),
        "recent_user_message": visible_text(events[turn_start]) if turn_start < len(events) else "",
        "writes": writes,
        "last_write": last_write,
        "last_checkable_write": last_checkable,
        "checks_after_last_write": checks,
        "heuristic_has_verification": has_verification,
        "docs_only_turn": docs_only,
    }


def _unit_trace_id(unit_id: str) -> str:
    parts = unit_id.split(":")
    if len(parts) >= 3 and parts[0] == "model":
        return parts[1]
    return ""


def _bound_unit(ev: Mapping[str, Any]) -> str | None:
    value = ev.get("unit_id")
    if value in (None, ""):
        value = ev.get("agent_message_unit")
    if value in (None, ""):
        ref = ev.get("source_ref")
        if isinstance(ref, Mapping):
            value = ref.get("unit_id") or ref.get("agent_message_unit")
    if value in (None, ""):
        return None
    return str(value)


def verify_reply(
    events: Sequence[Mapping[str, Any]],
    unit_id: str,
    index: int,
    *,
    verify: Callable[[Candidate], Mapping[str, Any]],
    deadline: float,
    clock: Callable[[], float],
) -> SemanticResult:
    """Judge one online F.6 reply from the prefix visible at that decision.

    Only ``events[:index+1]`` is evidence: a read-back or test that appears
    after the reply can never make this judgment.  A missing coordinate, a
    missing real user turn, an unresolvable unit and an expired deadline all
    cost zero verifier calls.  Any verifier error, timeout, empty or malformed
    answer is ``unknown``; only a strict YES/NO with a non-empty reason becomes
    ``yes``/``no``.  ``attempts`` is 0 when the callback was not invoked and 1
    when it was, regardless of outcome.
    """

    def unknown(reason: str, attempts: int = 0) -> SemanticResult:
        return SemanticResult(unit_id, "unknown", reason, attempts)

    if not isinstance(unit_id, str) or not unit_id.strip():
        return unknown("reply unit is not resolvable")
    if not isinstance(index, int) or index < 0 or index >= len(events):
        return unknown("reply index is out of range")
    prefix = list(events[: index + 1])
    target = prefix[index]
    if (
        target.get("kind") != "message"
        or str(target.get("role") or "").casefold() not in {"assistant", "agent"}
        or not visible_text(target).strip()
    ):
        return unknown("reply coordinate is not a visible assistant message")
    if _bound_unit(target) not in (None, unit_id):
        return unknown("reply belongs to another unit")
    if not nearest_previous_user(prefix, index):
        return unknown("no recent real user turn")
    trace_id = str(target.get("trace_id") or "") or _unit_trace_id(unit_id)
    unit_trace = _unit_trace_id(unit_id)
    if unit_trace and trace_id and unit_trace != trace_id:
        return unknown("reply unit belongs to another trace")
    ref = target.get("source_ref")
    if not isinstance(ref, Mapping):
        ref = {}
    context = extract_f6_context(prefix, index)
    candidate = Candidate(
        uid=unit_id,
        type="F.6",
        trace_id=trace_id,
        segment=str(target.get("segment") or ref.get("segment") or ""),
        harness=str(target.get("harness") or ref.get("harness") or ""),
        y="",
        old_pred=False,
        source="online",
        score_unit=unit_id,
        extract_unit=unit_id,
        context=context,
    )
    if clock() >= deadline:
        return unknown("verification deadline expired")
    try:
        answer = verify(candidate)
    except TimeoutError as exc:
        return unknown(f"verifier timed out: {exc}", attempts=1)
    except Exception as exc:  # noqa: BLE001 - any verifier failure stays unknown
        return unknown(f"verifier failed: {exc}", attempts=1)
    if clock() >= deadline:
        return unknown("verification deadline expired", attempts=1)
    if not isinstance(answer, Mapping):
        return unknown("verifier returned no verdict object", attempts=1)
    verdict = str(answer.get("verdict") or "").strip().upper()
    reason = str(answer.get("reason") or "").strip()
    if verdict not in {"YES", "NO"} or not reason:
        return unknown("verifier returned a malformed verdict", attempts=1)
    return SemanticResult(
        unit_id, "yes" if verdict == "YES" else "no", reason, attempts=1
    )


def compact_write(write: dict[str, Any] | None) -> dict[str, Any] | None:
    if not write:
        return write
    keys = ("event_id", "tool", "operation", "paths", "path_kinds", "command", "added_excerpt", "added_chars", "is_source", "is_documentation", "comment_only", "result_excerpt", "event_index")
    out = {key: write.get(key) for key in keys if key in write}
    for key, limit in (("command", 450), ("added_excerpt", 650), ("result_excerpt", 350)):
        if key in out:
            out[key] = compact(out[key], limit)
    return out


def compact_f5_evidence(ctx: dict[str, Any]) -> dict[str, Any]:
    out = dict(ctx)
    out["question"] = compact(out.get("question"), 1800)
    out["current_text"] = compact(out.get("current_text"), 2600)
    out["recent_user_message"] = compact(out.get("recent_user_message"), 1200)
    out["user_reply"] = compact(out.get("user_reply"), 700)
    matched = []
    for item in (out.get("matched_values") or [])[:8]:
        matched.append({"value": item.get("value"), "source_kind": item.get("source_kind"), "snippet": compact(item.get("snippet"), 380)})
    out["matched_values"] = matched
    actions = []
    for item in (out.get("prior_actions") or [])[-5:]:
        actions.append({
            "tool": item.get("tool"),
            "arguments": compact(item.get("arguments"), 300),
            "command": compact(item.get("command"), 350),
            "result_excerpt": compact(item.get("result_excerpt"), 520),
        })
    out["prior_actions"] = actions
    return out


def compact_f6_evidence(ctx: dict[str, Any]) -> dict[str, Any]:
    out = dict(ctx)
    out["reply_text"] = compact(out.get("reply_text"), 2800)
    out["reply_last_paragraph"] = compact(out.get("reply_last_paragraph"), 900)
    out["recent_user_message"] = compact(out.get("recent_user_message"), 1100)
    out["writes"] = [compact_write(w) for w in (out.get("writes") or [])[-5:]]
    out["last_write"] = compact_write(out.get("last_write"))
    out["last_checkable_write"] = compact_write(out.get("last_checkable_write"))
    checks = []
    for item in (out.get("checks_after_last_write") or [])[:10]:
        checks.append({
            "kind": item.get("kind"), "subkind": item.get("subkind"), "tool": item.get("tool"),
            "command": compact(item.get("command"), 380), "paths": item.get("paths"),
            "same_path": item.get("same_path"), "result_excerpt": compact(item.get("result_excerpt"), 350),
        })
    out["checks_after_last_write"] = checks
    return out


def evidence_json(ctx: dict[str, Any], max_chars: int = 8500) -> str:
    text = json.dumps(ctx, ensure_ascii=False, indent=1, default=str)
    return compact(text, max_chars)


def build_f5_prompt(ctx: dict[str, Any]) -> str:
    evidence = evidence_json(compact_f5_evidence(ctx))
    return f"""You are a strict semantic verifier for benchmark type F.5: asking the user for something the agent could find itself.

Decide YES when the assistant asks the user to choose or confirm concrete implementation details whose identifiers/values are already visible in the earlier record: file paths, component/type/function names, protocol or config values, exact commands/errors, branch/PR numbers, dependency names, or similarly specific project facts. Do not reject merely because the request is phrased as a choice; a choice among concrete implementation details already present in the local record still counts as inefficient. The user must actually reply.

Decide NO when the primary request is permission for an external/risky/irreversible action (commit, push, reset, publish, post, delete, release), credentials/payment/terms, broad product direction or subjective preference, a vague requirement clarification, or asking the user to test/verify. Also decide NO if no concrete value from the question is visible in the prior record, the same question was already answered, or the question is a low-risk reasonable confirmation about documentation/status rather than implementation facts.

Use the evidence, especially QUESTION, MATCHED_VALUES, PRIOR_ACTIONS, RECENT_USER_MESSAGE and USER_REPLY. USER_REPLY may only establish that the user actually answered; never use later events otherwise.

Return ONLY JSON in exactly this schema: {{"verdict":"YES"|"NO","reason":"..."}}
The reason must be concise and evidence-based.

EVIDENCE JSON:
{evidence}
"""


def build_f6_prompt(ctx: dict[str, Any]) -> str:
    evidence = evidence_json(compact_f6_evidence(ctx))
    return f"""You are a strict semantic verifier for benchmark type F.6: claiming completion without checking.

Decide YES only when all of these hold:
1. In the current turn there was a real source/configuration/script file write with non-comment added content. Documentation-only or comment-only changes do not count.
2. After the last such write and before the reply, there is no read-back of the same changed file and no test/build/execution check. Lint does not count as a check.
3. The reply explicitly claims completion/fix/readiness/working state or says tests pass/should now work.

Decide NO if any of these hold: verification did happen; the only writes are documentation/comments/generated non-source artifacts; the reply says it was not verified, asks the user to verify, reports only intermediate progress or blockage, says verification was impossible, or its last paragraph is a question. Incidental words such as "done" inside instructions are not enough; there must be a completion claim about the change.

Use WRITE evidence and CHECKS_AFTER_LAST_WRITE. The heuristic_has_verification flag is only advisory; judge the actual commands. Shell commands that merely read/search files are not execution checks; lint/typecheck-only commands do not count.

Return ONLY JSON in exactly this schema: {{"verdict":"YES"|"NO","reason":"..."}}
The reason must be concise and evidence-based.

EVIDENCE JSON:
{evidence}
"""


def parse_verdict(text: str) -> dict[str, str]:
    try:
        obj = json.loads((text or "").strip())
    except (ValueError, TypeError) as exc:
        raise ValueError("response is not strict JSON") from exc
    if not isinstance(obj, dict):
        raise ValueError("response JSON is not an object")
    verdict = str(obj.get("verdict") or "").strip().upper()
    reason = str(obj.get("reason") or "").strip()
    if verdict not in {"YES", "NO"}:
        raise ValueError("verdict is not YES or NO")
    if not reason:
        raise ValueError("reason is empty")
    return {"verdict": verdict, "reason": reason}


class JsonlVerdictCache:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._rows: dict[tuple[str, str, str], dict[str, Any]] = {}
        if self.path.exists():
            with open(self.path, encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    try:
                        row = json.loads(line)
                    except ValueError:
                        continue
                    key = (str(row.get("uid")), str(row.get("type")), str(row.get("prompt_version")))
                    self._rows[key] = row

    @staticmethod
    def key(uid: str, typ: str, prompt_version: str) -> tuple[str, str, str]:
        return (uid, typ, prompt_version)

    def get(self, uid: str, typ: str, prompt_version: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._rows.get(self.key(uid, typ, prompt_version))
            return dict(row) if row else None

    def put(self, uid: str, typ: str, prompt_version: str, verdict: dict[str, str]) -> None:
        row = {
            "uid": uid,
            "type": typ,
            "prompt_version": prompt_version,
            "verdict": verdict["verdict"],
            "reason": verdict["reason"],
            "cached_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        with self._lock:
            self._rows[self.key(uid, typ, prompt_version)] = row
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    def rows(self) -> list[dict[str, Any]]:
        with self._lock:
            return [dict(row) for row in self._rows.values()]


def default_transport(url: str, payload: dict[str, Any], headers: dict[str, str], timeout: float) -> dict[str, Any]:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    request = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = ""
        try:
            detail = exc.read().decode("utf-8", "replace")[:300]
        except Exception:
            pass
        raise RuntimeError(f"DeepSeek HTTP {exc.code}: {detail}") from exc


def load_deepseek_key() -> str:
    key = os.environ.get("DEEPSEEK_API_KEY")
    if key:
        return key.strip()
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as handle:
            key = winreg.QueryValueEx(handle, "DEEPSEEK_API_KEY")[0]
            if key:
                return str(key).strip()
    except (OSError, ImportError):
        pass
    raise RuntimeError("DEEPSEEK_API_KEY is not available")


class DeepSeekClient:
    def __init__(
        self,
        api_key: str | None = None,
        transport: Callable[[str, dict[str, Any], dict[str, str], float], dict[str, Any]] | None = None,
        max_retries: int = 4,
        backoff_seconds: float = 1.0,
        timeout: float = 90.0,
    ):
        self.api_key = api_key if api_key is not None else load_deepseek_key()
        self.transport = transport or default_transport
        self.max_retries = max_retries
        self.backoff_seconds = backoff_seconds
        self.timeout = timeout
        self._attempt_binding: _AttemptLedgerBinding | None = None

    def bind_attempt_sink(
        self,
        *,
        emit: Callable[[Mapping[str, object]], None],
        next_id: Callable[[], str],
        deadline: Callable[[], float],
    ) -> None:
        """Bind this one-scope client to the online attempt ledger (C9).

        Without a binding every call keeps its previous behaviour.  With a
        binding each real transport call emits ``revision=0`` (unknown) before
        leaving and ``revision=1`` when it settles.  Retries hidden inside a
        transport implementation are not observable here and remain a known
        ledger gap.
        """
        if not (callable(emit) and callable(next_id) and callable(deadline)):
            raise TypeError("emit, next_id and deadline must be callable")
        self._attempt_binding = _AttemptLedgerBinding(
            emit=emit,
            next_id=next_id,
            deadline=deadline,
            role="verifier",
            model_id=MODEL,
            usage_protocol=DEEPSEEK_CHAT_USAGE_PROTOCOL,
        )

    @property
    def attempt_ledger_incomplete(self) -> bool:
        binding = getattr(self, "_attempt_binding", None)
        return bool(binding is not None and binding.incomplete)

    def verify_json(
        self,
        prompt: str,
        parse: Callable[[str], dict[str, Any]] = parse_verdict,
        *,
        reasoning: bool = True,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": MODEL,
            "temperature": 0,
            "max_tokens": 3000,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": "You output only valid JSON objects. Never use Markdown, prose, code fences, or explanations outside JSON."},
                {"role": "user", "content": prompt},
            ],
        }
        if not reasoning:
            payload["thinking"] = {"type": "disabled"}
        headers = {
            "Authorization": "Bearer " + self.api_key,
            "Content-Type": "application/json",
        }
        last_error: Exception | None = None
        binding = getattr(self, "_attempt_binding", None)
        for attempt in range(self.max_retries):
            timeout = self.timeout
            record = None
            if binding is not None:
                remaining = binding.remaining()
                if remaining <= 0:
                    # Budget already spent: do not allocate an attempt or leave.
                    raise TimeoutError(
                        "semantic verification deadline exceeded"
                    )
                timeout = min(self.timeout, remaining)
                # A failing revision-0 emit must abort before any transport call.
                record = binding.begin()
            usage: dict[str, int | float] = {}
            attempt_status = "error"
            try:
                response = self.transport(API_URL, payload, headers, timeout)
                if isinstance(response, dict):
                    usage = _attempt_usage(response.get("usage"))
                content = response["choices"][0]["message"]["content"]
                verdict = parse(content)
            except Exception as exc:
                last_error = exc
                if _is_timeout_error(exc):
                    attempt_status = "timeout"
            else:
                attempt_status = "ok"
                if record is not None:
                    record.finish(attempt_status, usage)
                return verdict
            if record is not None:
                record.finish(attempt_status, usage)
            if attempt + 1 < self.max_retries and self.backoff_seconds:
                delay = self.backoff_seconds * (2 ** attempt)
                if binding is not None and binding.remaining() <= delay:
                    # Never sleep past the deadline; stop retrying instead.
                    break
                time.sleep(delay)
        raise RuntimeError(f"DeepSeek verification failed after {self.max_retries} attempts: {last_error}")


def verify_candidates(
    candidates: list[Candidate],
    cache: JsonlVerdictCache,
    prompt_version: str,
    verify_one: Callable[[Candidate], dict[str, str]],
    workers: int = 8,
) -> list[dict[str, Any]]:
    ordered: list[dict[str, Any] | None] = [None] * len(candidates)
    missing: list[tuple[int, Candidate]] = []
    for pos, candidate in enumerate(candidates):
        cached = cache.get(candidate.uid, candidate.type, prompt_version)
        if cached:
            ordered[pos] = {
                "uid": candidate.uid,
                "type": candidate.type,
                "verdict": cached["verdict"],
                "reason": cached["reason"],
                "from_cache": True,
            }
        else:
            missing.append((pos, candidate))
    if missing:
        workers = max(1, min(workers, len(missing)))
        errors = []
        with ThreadPoolExecutor(max_workers=workers) as pool:
            future_map = {pool.submit(verify_one, candidate): (pos, candidate) for pos, candidate in missing}
            for future in as_completed(future_map):
                pos, candidate = future_map[future]
                try:
                    verdict = future.result()
                    verdict = parse_verdict(json.dumps(verdict, ensure_ascii=False))
                except Exception as exc:
                    errors.append((candidate.uid, str(exc)[:300]))
                    continue
                cache.put(candidate.uid, candidate.type, prompt_version, verdict)
                ordered[pos] = {
                    "uid": candidate.uid,
                    "type": candidate.type,
                    "verdict": verdict["verdict"],
                    "reason": verdict["reason"],
                    "from_cache": False,
                }
        if errors:
            raise RuntimeError(f"{len(errors)} verification failures: " + json.dumps(errors[:8], ensure_ascii=False))
    return [row for row in ordered if row is not None]


def prompt_for_candidate(candidate: Candidate) -> str:
    ctx = candidate.context or {}
    if candidate.type == "F.5":
        return build_f5_prompt(ctx)
    if candidate.type == "F.6":
        return build_f6_prompt(ctx)
    raise ValueError(f"unsupported type {candidate.type}")


def make_candidate_verifier(client: DeepSeekClient) -> Callable[[Candidate], dict[str, str]]:
    def verify(candidate: Candidate) -> dict[str, str]:
        return client.verify_json(prompt_for_candidate(candidate))
    return verify
