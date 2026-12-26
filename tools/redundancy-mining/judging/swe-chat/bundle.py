"""Read layer over a bundle of coding-agent session transcripts.

A bundle is a read-only SQLite file ("window" is a contiguous slice of a
session) turned into the Event values every downstream module (evidence,
check, kappa) reads; the exports below are a contract.

Schema traps that fail silently:
1. source_json stringifies missing values as the literal "None" -- _clean.
2. system_event subtype lives in event.content (raw transcript line JSON), not
   source_json, a fixed 35-key profile record with no subtype key.
3. assistant_thinking source_json lacks char_count/model/token -- use len(content).
4. turn_number is not unique inside a window; only agent_events_for_turns may
   assume turn implies an agent event.

window_event.ordinal is per-window; session-wide queries order by
(turn_number, transcript_line).

Usage::

    py -3.13 bundle.py --window <window_id> [--db PATH]

Prints the rendered event stream and the prescan facts for one window.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sqlite3
import sys
from collections import defaultdict
from dataclasses import dataclass, replace
from pathlib import Path

DEFAULT_DB = r"D:\work\auto_promotion\token_reduce\.tmp\swe-chat-full2\candidates.sqlite"
AGENT_TURN_TYPES = frozenset({"tool_use", "assistant_response", "assistant_thinking"})
NOISE_TURN_TYPES = frozenset({"progress", "file_snapshot"})
RESET_SUBTYPES = frozenset({"compact_boundary", "microcompact_boundary"})
READ_TOOLS = frozenset({"Read", "read", "Grep", "grep", "Glob", "glob"})
WRITE_TOOLS = frozenset({"Write", "write", "Edit", "edit", "NotebookEdit", "MultiEdit",
                         "apply_patch", "ApplyPatch"})
KEY_ARGS = ("file_path", "filePath", "command", "pattern", "path", "url",
            "query", "description", "skill")
MAX_RENDERED_EVENTS = 34
HEAD_KEEP, TAIL_KEEP = 14, 18
CLEAR_MARKER = "<command-name>/clear</command-name>"


@dataclass(frozen=True)
class Event:
    ordinal: int; turn: int; turn_type: str; role: str | None; content: str
    tool: str | None            # source_json.tool_name
    payload: dict               # tool_use only: json.loads(event.content); {} otherwise
    tool_call_id: str | None; timestamp: str | None
    char_count: int             # source_json.char_count if numeric else len(content)
    output_tokens: int; input_tokens: int; cache_read_input_tokens: int   # 0 when absent
    pushback: str | None        # source_json.prompt_pushback
    subtype: str | None         # system_event only, from event.content
    is_continuation: bool; failed: bool
    session_id: str; model: str | None; repo_id: str | None; agent: str | None


def _clean(v):
    """Map the literal "None"/"" that source_json stores to Python None."""
    if v is None or v == "None" or v == "":
        return None
    return v


def _as_int(v):
    """int of a source_json value, 0 when absent."""
    v = _clean(v)
    if v is None:
        return 0
    try:
        return int(v)
    except (TypeError, ValueError):
        return 0


def _loads(s):
    """json.loads(s) as a dict; {} on empty or unparseable input."""
    if not s:
        return {}
    try:
        d = json.loads(s)
        return d if isinstance(d, dict) else {}
    except (ValueError, TypeError):
        return {}


def _to_event(ordinal: int, r) -> Event:
    sj = _loads(r["source_json"])
    turn_type = r["turn_type"]
    content = r["content"] or ""
    payload = _loads(content) if turn_type == "tool_use" else {}
    if not isinstance(payload, dict):
        payload = {}
    # subtype lives in content, the raw transcript line; source_json has none.
    subtype = _loads(content).get("subtype") if turn_type == "system_event" else None
    cc = _clean(sj.get("char_count"))
    return Event(
        ordinal=ordinal,
        turn=r["turn_number"],
        turn_type=turn_type,
        role=_clean(r["role"]),
        content=content,
        tool=_clean(sj.get("tool_name")),
        payload=payload,
        tool_call_id=_clean(sj.get("tool_call_id")),
        timestamp=_clean(sj.get("timestamp")),
        char_count=_as_int(cc) if cc is not None else len(content),
        output_tokens=_as_int(sj.get("output_tokens")),
        input_tokens=_as_int(sj.get("input_tokens")),
        cache_read_input_tokens=_as_int(sj.get("cache_read_input_tokens")),
        pushback=_clean(sj.get("prompt_pushback")),
        subtype=subtype,
        is_continuation=bool(_clean(sj.get("is_continuation"))),
        failed=False,
        session_id=r["session_id"],
        model=_clean(sj.get("model")),
        repo_id=_clean(sj.get("repo_id")),
        agent=_clean(sj.get("agent")),
    )


def _mark_failed(events: list[Event]) -> dict[int, str]:
    """ordinal -> error text for tool_use whose paired tool_result errors.

    A tool_use is failed when its paired tool_result content, left-stripped,
    starts with <tool_use_error>. Pair by tool_call_id when both sides carry
    one, else the next tool_result. Nothing else counts.
    """
    failed = {}
    for i, ev in enumerate(events):
        if ev.turn_type != "tool_use":
            continue
        for tr in events[i + 1:]:
            if tr.turn_type != "tool_result":
                continue
            if ev.tool_call_id and tr.tool_call_id and tr.tool_call_id != ev.tool_call_id:
                continue
            if tr.content.lstrip().startswith("<tool_use_error>"):
                failed[ev.ordinal] = tr.content
            break
    return failed


def _with_failed(events: list[Event]) -> list[Event]:
    failed = _mark_failed(events)
    return (events if not failed else
            [replace(ev, failed=ev.ordinal in failed) for ev in events])


def open_bundle(path: str = DEFAULT_DB) -> sqlite3.Connection:
    conn = sqlite3.connect("file:" + Path(path).as_posix() + "?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def load_window(conn: sqlite3.Connection, window_id: str) -> list[Event]:
    conn.row_factory = sqlite3.Row   # _to_event indexes rows by column name
    rows = conn.execute("""
        SELECT we.ordinal, e.turn_number, e.turn_type, e.role, e.content,
               e.source_json, e.session_id
        FROM window_event we JOIN event e USING (event_id)
        WHERE we.window_id = ?
        ORDER BY we.ordinal""", (window_id,)).fetchall()
    return _with_failed([_to_event(r["ordinal"], r) for r in rows])


def load_session(conn: sqlite3.Connection, session_id: str) -> list[Event]:
    conn.row_factory = sqlite3.Row   # _to_event indexes rows by column name
    rows = conn.execute("""
        SELECT e.turn_number, e.turn_type, e.role, e.content,
               e.source_json, e.session_id
        FROM event e
        WHERE e.session_id = ?
        ORDER BY e.turn_number, e.transcript_line""", (session_id,)).fetchall()
    # No stored session-wide ordinal; number sequentially from 0.
    return _with_failed([_to_event(i, r) for i, r in enumerate(rows)])


def agent_events_for_turns(events: list[Event], turns) -> list[Event]:
    """Agent-side events with turn in `turns`, in ordinal order (trap 4)."""
    want = set(turns)
    return [ev for ev in events
            if ev.turn in want and ev.turn_type in AGENT_TURN_TYPES]


def is_context_reset(ev: Event) -> bool:
    """True when the corpus records that the agent's context was thrown away.

    The three ways: a system_event compact boundary, a /clear injected into the
    transcript, or a continued user_prompt. Shared by every downstream module.
    """
    return ((ev.turn_type == "system_event" and ev.subtype in RESET_SUBTYPES)
            or (ev.turn_type == "system_injected" and CLEAR_MARKER in ev.content)
            or (ev.turn_type == "user_prompt" and ev.is_continuation))


def _norm_cmd(s):
    """Collapse whitespace so trivially-formatted repeats still compare equal.

    `command` is not always a string. Some harnesses pass argv as a list, and
    one such window aborted three chunks of the full run before this coerced
    instead of assuming; anything non-string is rendered stably so equal
    commands still compare equal.
    """
    if s is None:
        return ""
    if not isinstance(s, str):
        s = (" ".join(str(x) for x in s) if isinstance(s, (list, tuple))
             else json.dumps(s, sort_keys=True, ensure_ascii=False)
             if isinstance(s, dict) else str(s))
    return re.sub(r"\s+", " ", s).strip()


def _paths_for(tool: str | None, p: dict) -> list[str]:
    """Path(s) a tool_use targets; apply_patch carries paths in the patch body."""
    path = p.get("file_path") or p.get("filePath")
    if path:
        return [path]
    if tool in ("apply_patch", "ApplyPatch"):
        # Codex harnesses have zero tool_use events in this bundle; may never fire.
        body = next((p[k] for k in ("input", "patch", "content")
                     if isinstance(p.get(k), str)), "")
        return re.findall(r"^\*\*\* (?:Add|Update|Delete) File: (.+)$", body,
                          re.MULTILINE)
    return []


def prescan(events: list[Event]) -> list[str]:
    """Mechanically decidable repetition facts. Evidence, not verdicts.

    Deliberately narrow: consecutive Edits to different hunks, and reads at
    different offsets, are normal work and stay unflagged. A write is only
    reported when the later one *supersedes* the earlier; a read only when the
    agent already held the bytes (identical args, or whole-file read first).
    """
    facts = []
    seen_call = {}
    reads = defaultdict(list)      # path -> [(turn, offset, limit, argsig)]
    writes = defaultdict(list)     # path -> [(turn, tool, old, new)]
    last_cmd = {}
    for i, ev in enumerate(events):
        if ev.turn_type != "tool_use":
            continue
        tool = ev.tool or "?"
        p = ev.payload
        argsig = json.dumps(p, sort_keys=True, ensure_ascii=False)
        sig = hashlib.sha1((tool + "|" + argsig).encode()).hexdigest()
        if sig in seen_call:
            kind = "DUP-OBSERVE" if tool in READ_TOOLS else "DUP-CALL"
            facts.append(f"{kind} {tool} t{seen_call[sig]} == t{ev.turn} "
                         f"(identical args; state may still differ)")
        else:
            seen_call[sig] = ev.turn

        cmd = _norm_cmd(p.get("command", ""))
        if cmd:
            if cmd in last_cmd:
                facts.append(f"DUP-CMD t{last_cmd[cmd]} == t{ev.turn}: {cmd[:70]}")
            last_cmd[cmd] = ev.turn

        # A failed call wrote nothing (a rejected Edit is neither read nor write),
        # but still takes part in the DUP checks above and reports its own fact.
        if ev.failed:
            err = _paired_error(events, i)
            facts.append(f"FAILED-CALL t{ev.turn} {tool}: {err[:60]}")
            continue

        for path in _paths_for(tool, p):
            name = path.split("/")[-1]
            wrote_after = lambda t: any(w[0] > t for w in writes[path])  # noqa: E731
            if tool in READ_TOOLS:
                off, lim = p.get("offset"), p.get("limit")
                for t0, o0, l0, s0 in reads[path]:
                    if wrote_after(t0):
                        continue
                    if s0 == argsig:
                        facts.append(f"RE-READ-EXACT t{t0} -> t{ev.turn}: {name}")
                        break
                    if o0 is None and l0 is None:
                        facts.append(f"RE-READ-SUBSET t{t0} read whole file, "
                                     f"t{ev.turn} reads it again: {name}")
                        break
                reads[path].append((ev.turn, off, lim, argsig))

            if tool in WRITE_TOOLS:
                old, new = p.get("old_string"), p.get("new_string")
                for t0, tool0, old0, new0 in writes[path]:
                    superseded = None
                    if tool0 in ("Write", "write") and tool in ("Write", "write"):
                        superseded = "whole file rewritten"
                    elif new0 and old and (new0.strip() in old or old.strip() in new0):
                        superseded = "later edit rewrites what the earlier one wrote"
                    elif old0 and old and old0 == old:
                        superseded = "same old_string targeted twice"
                    if superseded:
                        facts.append(f"SUPERSEDED-WRITE t{t0} -> t{ev.turn} "
                                     f"({superseded}): {name}")
                        break
                writes[path].append((ev.turn, tool, old, new))

    for path, ws in writes.items():
        for i, (t1, _, o1, n1) in enumerate(ws):
            for t2, _, o2, n2 in ws[i + 1:]:
                if o1 and n1 and o2 == n1 and n2 == o1:
                    facts.append(f"EDIT-THEN-REVERT t{t1} undone by t{t2}: "
                                 f"{path.split('/')[-1]}")
    return facts


def _paired_error(events: list[Event], i: int) -> str:
    """Error text of the tool_result paired with the tool_use at index i."""
    ev = events[i]
    for tr in events[i + 1:]:
        if tr.turn_type != "tool_result":
            continue
        if ev.tool_call_id and tr.tool_call_id and tr.tool_call_id != ev.tool_call_id:
            continue
        return tr.content
    return ""


def brief(payload: dict, limit: int = 130) -> str:
    bits = []
    for k in KEY_ARGS:
        v = payload.get(k)
        if v not in (None, "", [], {}):
            bits.append(f"{k}={json.dumps(v, ensure_ascii=False)[:85]}")
    for k in ("old_string", "new_string", "content"):
        v = payload.get(k)
        if isinstance(v, str):
            bits.append(f"{k}[{len(v)}ch]")
    return ("  ".join(bits) or json.dumps(payload, ensure_ascii=False)[:limit])[:limit + 90]


def render_line(ev: Event) -> str:
    tt = ev.turn_type
    if tt == "tool_use":
        body = f"[{ev.tool}] {brief(ev.payload)}"
    elif tt == "tool_result":
        body = ev.content.replace("\n", " ⏎ ")[:90]
    elif tt == "user_prompt":
        body = ev.content.replace("\n", " ⏎ ")[:300]
        if ev.pushback:
            body = f"<{ev.pushback}> {body}"
    elif tt == "assistant_thinking":
        body = ev.content.replace("\n", " ⏎ ")[:150]
    elif tt == "system_event":
        body = (f"[CONTEXT-RESET {ev.subtype}]" if ev.subtype in RESET_SUBTYPES
                else "[API-ERROR]")
    else:
        body = ev.content.replace("\n", " ⏎ ")[:150]
    return f"  t{ev.turn:<6}{tt:<18}{body}"


def render_events(events: list[Event]) -> tuple[str, int]:
    """The stream an LLM judge reads, plus how many events were elided.

    Context resets stop being noise: a compact boundary is the one fact a judge
    must not miss, so reset/api_error system_events are kept while other
    system_event rows are dropped with progress/file_snapshot.
    """
    kept = [ev for ev in events if ev.turn_type not in NOISE_TURN_TYPES
            and not (ev.turn_type == "system_event"
                     and ev.subtype not in RESET_SUBTYPES and ev.subtype != "api_error")]
    n = len(kept)
    if n > MAX_RENDERED_EVENTS:
        extras = [i for i, e in enumerate(kept) if e.turn_type in ("user_prompt", "system_event")]
        keep = sorted(set(range(HEAD_KEEP)) | set(range(n - TAIL_KEEP, n)) | set(extras))
        n_elided = n - len(keep)
    else:
        keep = list(range(n))
        n_elided = 0

    lines = []
    prev = -2
    for i in keep:
        if i != prev + 1:
            lines.append(f"      ...[{i - prev - 1} elided]...")
        prev = i
        lines.append(render_line(kept[i]))
    return "\n".join(lines), n_elided


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--window", required=True, help="window_id to render")
    ap.add_argument("--db", default=DEFAULT_DB, help="candidate bundle (read-only)")
    args = ap.parse_args(argv)
    # CJK-heavy corpus vs the GBK Windows console: reconfigure stdout to UTF-8.
    sys.stdout.reconfigure(encoding="utf-8")
    conn = open_bundle(args.db)
    events = load_window(conn, args.window)
    text, n_elided = render_events(events)
    print(f"WINDOW {args.window}  ev={len(events)}  elided={n_elided}")
    print(text)
    facts = prescan(events)
    if facts:
        print("PRESCAN:")
        for f in facts:
            print("   * " + f)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
