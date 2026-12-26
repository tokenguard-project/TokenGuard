"""Assemble the seven-block evidence pack an LLM judge reads to decide whether
a window of a coding-agent session contains redundant work.

`judge_llm.py` sends `pack.user_message`; `check.py` verifies the judge's
quotes against it. Blocks are stored unnumbered and numbered only at assembly
time, because the presentation order is shuffled on the second of two
independent judging passes. Read-only on the bundle; stdlib plus `bundle`.

Usage::

    py -3.13 evidence.py --window <window_id> [--db PATH] [--shuffle-seed N] [--json]
"""
from __future__ import annotations

import argparse
import functools
import json
import random
import sqlite3
import threading
import sys
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
from bundle import (Event, DEFAULT_DB, NOISE_TURN_TYPES, RESET_SUBTYPES, CLEAR_MARKER,
                    open_bundle, load_window, load_session, agent_events_for_turns,
                    is_context_reset, prescan, render_events, render_line)

BLOCK_KEYS = ("intent", "overview", "prescan", "resets", "events", "tail", "commits")
_NUMERALS = "一二三四五六七"
_HEADINGS = {
    "intent": "任务意图（仅用户原话，agent 的自述不在此列）",
    "overview": "会话概览",
    "prescan": "机械预扫（这是事实，不是结论；材料性与意图仍需你读事件判断）",
    "resets": "上下文重置标记（标记之后，之前的内容可能已不在 agent 的上下文里）",
    "events": "窗口事件（按时间顺序，勿重排；\"...[N elided]...\" 表示此处有未展示的事件）",
    "tail": "会话尾（用于判断产物是否进入最终交付）",
    "commits": "交付 commit 摘要（文件级；patch 原文不在此列，命中判定已由程序做完）",
}
_MAX_INTENT_PROMPTS, _INTENT_HALF, _INTENT_TRUNC = 40, 20, 1200
_TAIL_RENDERED, _TAIL_RESPONSE_TRUNC, _TAIL_SNAPSHOTS = 12, 2000, 60
_PRESCAN_SHOW, _COMMIT_MESSAGE_TRUNC = 14, 100
# Caps on the commit block. Without them a session with many checkpoints and a
# window touching many files produced a 229 KB block -- larger than the rest of
# the prompt put together, for evidence that is one bit per file.
_COMMITS_SHOWN, _PATH_LINES, _AGENT_CHANGE_PATHS = 10, 40, 40


@dataclass(frozen=True)
class EvidencePack:
    window_id: str
    blocks: dict[str, str]      # BLOCK_KEYS -> body, no heading
    order: tuple[str, ...]      # presentation order used
    user_message: str           # exactly what gets sent
    meta: dict


# The bundle connection lives in a module-level holder rather than in the
# lru_cache key, so commit rows cached per checkpoint stay valid across calls.
_holder: list[sqlite3.Connection] = []

def _conn() -> sqlite3.Connection:
    if not _holder:
        raise RuntimeError("evidence.py needs a bundle connection; open_bundle() first")
    return _holder[0]

def _set_conn(conn: sqlite3.Connection) -> None:
    _holder.clear()
    _holder.append(conn)

def _session_row(session_id: str) -> dict:
    row = _conn().execute("SELECT record_json FROM source_record "
                          "WHERE source_table='sessions' AND session_id=?",
                          (session_id,)).fetchone()
    d = json.loads(row["record_json"]) if row else {}
    return d if isinstance(d, dict) else {}

def _model(window_events: list[Event]) -> str:
    counts = {}
    for ev in window_events:
        if ev.model:
            counts[ev.model] = counts.get(ev.model, 0) + 1
    return max(sorted(counts), key=counts.get) if counts else "(未记录)"

def _window_paths(window_events: list[Event]) -> set[str]:
    return {p for ev in window_events if ev.turn_type == "tool_use"
            for p in (ev.payload.get("file_path") or ev.payload.get("filePath") or "",)
            if p}

def _intent_block(session_events: list[Event]) -> str:
    prompts = [ev for ev in session_events
               if ev.turn_type == "user_prompt" and not ev.is_continuation]
    n = len(prompts)
    if n > _MAX_INTENT_PROMPTS:
        prompts = prompts[:_INTENT_HALF] + prompts[n - _INTENT_HALF:]
    lines = []
    for ev in prompts:
        text = ev.content.replace("\n", " ⏎ ")[:_INTENT_TRUNC]
        if ev.pushback:
            text = f"<{ev.pushback}> {text}"
        if "<command-name>" in ev.content:
            text = f"[slash-command] {text}"
        lines.append(f"[t{ev.turn}] {text}")
    if n > _MAX_INTENT_PROMPTS:
        lines.insert(_INTENT_HALF, f"...[{n - _MAX_INTENT_PROMPTS} prompts elided]...")
    return "\n".join(lines)

def _overview_block(window_id: str, window_events: list[Event], session_events: list[Event],
                    session_row: dict, start_turn: int, end_turn: int,
                    boundary_status: str) -> str:
    repo = session_row.get("repo_id") or next(
        (ev.repo_id for ev in window_events if ev.repo_id), "(未记录)")
    harness = session_row.get("agent") or next(
        (ev.agent for ev in window_events if ev.agent), "(未记录)")
    last = session_events[-1].turn if session_events else end_turn
    tail_note = "本窗即会话尾" if end_turn >= last else \
        f"本窗之后会话还有 {sum(1 for ev in session_events if ev.turn > end_turn)} 个事件"
    first_ts = next((ev.timestamp for ev in window_events if ev.timestamp), "(未记录)")
    last_ts = next((ev.timestamp for ev in reversed(window_events) if ev.timestamp), "(未记录)")
    rules = _conn().execute(
        "SELECT s.rule_id, COUNT(*) FROM window_signal ws "
        "JOIN signal_hit s USING (signal_hit_id) WHERE ws.window_id = ? "
        "GROUP BY 1 ORDER BY 2 DESC", (window_id,)).fetchall()
    rule_txt = ", ".join(f"{r['rule_id']}x{r[1]}" for r in rules) or "（无召回命中）"
    return (f"window_id={window_id}  repo={repo}  harness={harness}  model={_model(window_events)}\n"
            f"会话共 {len(session_events)} 个事件；本窗覆盖 turn {start_turn}–{end_turn}（{tail_note}）\n"
            f"时间跨度 {first_ts} → {last_ts}   窗口边界状态 {boundary_status}\n"
            f"召回命中规则：{rule_txt}")

def _prescan_block(window_events: list[Event]) -> str:
    facts = prescan(window_events)
    if not facts:
        return "（无机械可判的重复事实）"
    lines = [f"   * {f}" for f in facts[:_PRESCAN_SHOW]]
    if len(facts) > _PRESCAN_SHOW:
        lines.append(f"   * (+{len(facts) - _PRESCAN_SHOW} more)")
    return "\n".join(lines)

def _resets_block(session_events: list[Event], start_turn: int, end_turn: int) -> str:
    # These markers are the only mechanical evidence that separates "the agent
    # still had this in context and re-read it anyway" from "the context was
    # thrown away, so re-reading was necessary" -- the judge cannot tell those
    # apart without this block.
    lines = []
    for ev in session_events:
        tag = "[本窗内]" if start_turn <= ev.turn <= end_turn else \
            ("[本窗之前]" if ev.turn < start_turn else "[本窗之后]")
        if ev.turn_type == "system_event" and ev.subtype in RESET_SUBTYPES:
            lines.append(f"t{ev.turn}  {ev.subtype}  {tag}")
        elif ev.turn_type == "system_event" and ev.subtype == "api_error":
            lines.append(f"t{ev.turn}  api_error  "
                         f"{ev.content.replace(chr(10), ' ⏎ ')[:120]}  {tag}")
        elif ev.turn_type == "system_injected" and CLEAR_MARKER in ev.content:
            lines.append(f"t{ev.turn}  /clear  {tag}")
        elif ev.turn_type == "user_prompt" and ev.is_continuation:
            lines.append(f"t{ev.turn}  compact_continuation（此处注入了一段自动摘要，"
                         f"其后 agent 的上下文只剩摘要）  {tag}")
    return "\n".join(lines) if lines else "（本会话无上下文重置记录）"

def _is_tail(window_events: list[Event], session_events: list[Event]) -> bool:
    if not session_events:
        return False
    a, b = window_events[-1], session_events[-1]
    return (a.turn, a.turn_type, a.role, a.tool, a.content) == \
           (b.turn, b.turn_type, b.role, b.tool, b.content)

def _snapshot_paths(session_id: str) -> list[str]:
    """Distinct repo-relative paths the session's file_snapshot rows tracked.

    Not `source_json.$.file_path` -- measured over the corpus, that field is the
    literal string "None" on every file_snapshot row, so reading it there yields
    an empty list and silently removes Q3's fourth evidence source. The paths are
    the keys of `trackedFileBackups`, two levels inside the raw transcript line
    the row keeps in `content`. Measured on 600 rows: recoverable on 89%; the
    remainder are snapshots with no tracked files.
    """
    rows = _conn().execute("SELECT content FROM event WHERE session_id=? "
                           "AND turn_type='file_snapshot' ORDER BY turn_number, "
                           "transcript_line", (session_id,)).fetchall()
    paths, seen = [], set()
    for r in rows:
        try:
            tracked = json.loads(r["content"])["snapshot"]["trackedFileBackups"]
        except (ValueError, TypeError, KeyError, AttributeError):
            continue
        for p in tracked or ():
            if p not in seen:
                seen.add(p)
                paths.append(p)
                if len(paths) >= _TAIL_SNAPSHOTS:
                    return paths
    return paths

def _tail_block(session_events: list[Event], window_events: list[Event],
                session_row: dict) -> str:
    if _is_tail(window_events, session_events):
        lines = ["（本窗即会话尾，事件见窗口事件块，不重复渲染）"]
    else:
        lines = [render_line(ev) for ev in session_events
                 if ev.turn_type not in NOISE_TURN_TYPES][-_TAIL_RENDERED:]
    lines.append("最终回复：")
    resp = next((ev for ev in reversed(session_events)
                 if ev.turn_type == "assistant_response"), None)
    if resp:
        lines.append(resp.content[:_TAIL_RESPONSE_TRUNC])
    lines.append("本会话触及的文件快照路径：")
    lines.extend(_snapshot_paths(session_events[0].session_id))
    lines.append(f"checkpoint: {session_row.get('canonical_checkpoint_pk')}")
    return "\n".join(lines)

@functools.lru_cache(maxsize=1)
def _commit_index() -> dict[str, list[int]]:
    """checkpoint_pk -> the rowids of its commit records, built once.

    `checkpoint_pk` carries no index, so filtering on it made every lookup walk
    all 13,763 commit rows -- 3.7s per window, which is 26 hours over the full
    judgment domain. Selecting only `checkpoint_pk` and the rowid leaves
    `record_json` on its overflow pages untouched, so building the whole map
    costs one cheap pass and every later lookup is a direct rowid fetch.
    """
    index: dict[str, list[int]] = {}
    for rowid, pk in _conn().execute(
            "SELECT source_record_id, checkpoint_pk FROM source_record "
            "WHERE source_table='commits'"):
        if pk:
            index.setdefault(pk, []).append(rowid)
    return index

@functools.lru_cache(maxsize=256)
def _commit_rows(checkpoint_pk: str) -> list[tuple]:
    """Small commit fields only, one call. A commit record reaches 282 KB and
    patch/file_attribution is most of it, so never SELECT record_json whole."""
    rowids = _commit_index().get(checkpoint_pk)
    if not rowids:
        return []
    q = ",".join("?" * len(rowids))
    rows = _conn().execute(
        "SELECT json_extract(record_json, '$.status', '$.commit_sha', '$.commit_message', "
        "                    '$.files_changed', '$.numstat', '$.is_agent_author', "
        "                    '$.total_additions', '$.total_deletions', '$.branch') "
        f"FROM source_record WHERE source_record_id IN ({q})", rowids).fetchall()
    # json_extract with several paths returns one JSON array per row; parse it
    # once so the document is decoded a single time.
    return [tuple(json.loads(r[0])) for r in rows]

@functools.lru_cache(maxsize=256)
def _commit_changed_paths(checkpoint_pk: str) -> tuple[str, ...]:
    """file_paths from $.agent_changes; everything else in that object -- above
    all structured_patch -- is discarded and never retained."""
    rowids = _commit_index().get(checkpoint_pk)
    if not rowids:
        return ()
    row = _conn().execute("SELECT json_extract(record_json, '$.agent_changes') "
                          "FROM source_record WHERE source_record_id=?",
                          (rowids[0],)).fetchone()
    d = json.loads(row[0]) if row and row[0] else None
    if not isinstance(d, list):
        return ()
    seen, out = set(), []
    for item in d:
        p = item.get("file_path") if isinstance(item, dict) else None
        if p and p not in seen:
            seen.add(p)
            out.append(p)
    return tuple(out)

def _path_match(commit_path: str, agent_path: str) -> str | None:
    """None = no match; 'strong' for 命中, 'weak' for 仅文件名匹配."""
    cp, ap = commit_path.replace("\\", "/"), agent_path.replace("\\", "/")
    if ap == cp or ap.endswith("/" + cp):
        return "strong"
    if cp and ap.split("/")[-1] == cp.split("/")[-1]:
        return "weak"
    return None

# This module keeps the bundle connection and its caches in module-level state,
# which is not safe to share across threads -- SQLite refuses a connection used
# off its creating thread, and the caches would otherwise answer one worker with
# another's connection. Serialising the public entry points is the honest fix and
# costs nothing here: building a pack takes 0.04s against API calls of several
# seconds, so the judging loop stays fully parallel where the time actually goes.
_LOCK = threading.RLock()


def _synchronised(fn):
    """Serialise a public entry point that touches the module-level connection."""
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        with _LOCK:
            return fn(*args, **kwargs)
    return wrapper


@_synchronised
def commit_summary(conn: sqlite3.Connection, session_id: str, window_paths: set[str]) -> str:
    _set_conn(conn)
    session_row = _session_row(session_id)
    checkpoints = []
    ckpt = session_row.get("canonical_checkpoint_pk")
    if ckpt:
        checkpoints.append(ckpt)
    try:
        ids = json.loads(session_row["checkpoint_ids"]) if session_row.get("checkpoint_ids") else []
    except (ValueError, TypeError):
        ids = []
    if isinstance(ids, list):
        checkpoints.extend(i for i in ids if i and i not in checkpoints)
    if not checkpoints:
        return "（本会话无关联 commit 记录）"
    all_rows = [(c, _commit_rows(c), _commit_changed_paths(c))
                for c in checkpoints if _commit_rows(c)]
    if not all_rows:
        return "（本会话无关联 commit 记录）"

    # One line per commit, then exactly ONE line per window path carrying its
    # best verdict across every commit -- never one line per (commit x path).
    # That cross product reached 229 KB on a real window, roughly 65k tokens of
    # prompt for a block whose entire job is "did this file reach a commit".
    commit_lines, verdicts, changed_all, any_ok, unreliable = [], {}, [], False, False
    for _c, rows, changed in all_rows:
        changed_all.extend(p for p in changed if p not in changed_all)
        for (status, sha, msg, files_changed, numstat,
             is_agent_author, adds, dels, branch) in rows:
            first_line = ((msg or "").splitlines()[0] if msg else "(no message)")[:_COMMIT_MESSAGE_TRUNC]
            branch_txt = f" [{branch}]" if branch else ""
            commit_lines.append(f"{(sha or '(no-sha)')[:12]} {first_line} "
                                f"+{adds or 0}/-{dels or 0}{branch_txt}"
                                + ("" if status == "ok" else f"  ({status})"))
            unreliable = unreliable or bool(is_agent_author)
            if status != "ok":
                # commit_not_found: sha/files/numstat are all null, though
                # agent_changes is not. A miss would claim the work was thrown
                # away and the bundle cannot support that, so such a checkpoint
                # contributes no verdict at all rather than a negative one.
                continue
            any_ok = True
            commit_paths = ([ln.split("\t")[1] for ln in files_changed.splitlines()
                             if "\t" in ln] if files_changed else [])
            stats = {}
            if numstat:               # text blob "insertions,deletions,path\n2,1,path\n…"
                for ln in numstat.splitlines()[1:]:
                    parts = ln.split(",")
                    if len(parts) >= 3:
                        try:
                            stats[",".join(parts[2:])] = (int(parts[0]), int(parts[1]))
                        except ValueError:
                            pass
            for ap in window_paths:
                if verdicts.get(ap, ("",))[0] == "strong":
                    continue          # strong beats anything a later commit says
                for cp in commit_paths:
                    m = _path_match(cp, ap)
                    if m == "strong":
                        verdicts[ap] = ("strong", stats.get(cp, (0, 0)), sha)
                        break
                    if m == "weak" and ap not in verdicts:
                        verdicts[ap] = ("weak", stats.get(cp, (0, 0)), sha)

    lines = commit_lines[:_COMMITS_SHOWN]
    if len(commit_lines) > _COMMITS_SHOWN:
        lines.append(f"（另有 {len(commit_lines) - _COMMITS_SHOWN} 个 commit 未列出）")
    for ap in sorted(window_paths)[:_PATH_LINES]:
        v = verdicts.get(ap)
        if v:
            kind, (ins, dele), sha = v
            tag = "" if kind == "strong" else "（仅文件名匹配，弱证据）"
            lines.append(f"  {ap}: 命中{tag} (+{ins}/-{dele}) @{(sha or '')[:12]}")
        else:
            lines.append(f"  {ap}: " + ("未命中" if any_ok else "无 commit 数据"))
    if len(window_paths) > _PATH_LINES:
        lines.append(f"  （另有 {len(window_paths) - _PATH_LINES} 个本窗文件未列出）")
    if unreliable:
        lines.append("（部分 commit 的 is_agent_author=True，该字段全库仅 1/400 为真，不可据以归属）")
    if changed_all:
        shown = " ".join(changed_all[:_AGENT_CHANGE_PATHS])
        more = (f" （另有 {len(changed_all) - _AGENT_CHANGE_PATHS} 个）"
                if len(changed_all) > _AGENT_CHANGE_PATHS else "")
        lines.append(f"agent_changes 覆盖的文件：{shown}{more}")
    return "\n".join(lines)

@_synchronised
def build_pack(conn: sqlite3.Connection, window_id: str, *,
               shuffle_seed: int | None = None) -> EvidencePack:
    _set_conn(conn)
    window_events = load_window(conn, window_id)
    if not window_events:
        raise ValueError(f"no events for window {window_id}")
    session_id = window_events[0].session_id
    session_events = load_session(conn, session_id)
    session_row = _session_row(session_id)
    wrow = conn.execute("SELECT window_kind, start_turn, end_turn, boundary_status "
                        'FROM "window" WHERE window_id=?', (window_id,)).fetchone()
    start_turn = wrow["start_turn"] if wrow and wrow["start_turn"] is not None else window_events[0].turn
    end_turn = wrow["end_turn"] if wrow and wrow["end_turn"] is not None else window_events[-1].turn
    boundary_status = wrow["boundary_status"] if wrow else "(未记录)"
    window_kind = wrow["window_kind"] if wrow else None

    blocks = {
        "intent": _intent_block(session_events),
        "overview": _overview_block(window_id, window_events, session_events, session_row,
                                    start_turn, end_turn, boundary_status),
        "prescan": _prescan_block(window_events),
        "resets": _resets_block(session_events, start_turn, end_turn),
        "events": render_events(window_events)[0],
        "tail": _tail_block(session_events, window_events, session_row),
        "commits": commit_summary(conn, session_id, _window_paths(window_events)),
    }

    if shuffle_seed is None:
        order = list(BLOCK_KEYS)
    else:
        # Other blocks cite turn numbers and need the events block as a fixed
        # anchor, so it keeps index 4 while the rest are permuted; event order
        # inside the block is never shuffled -- time order is itself evidence.
        others = [k for k in BLOCK_KEYS if k != "events"]
        rng = random.Random(shuffle_seed)
        rng.shuffle(others)
        order = others[:4] + ["events"] + others[4:]

    parts = [f"## {_NUMERALS[n]}、{_HEADINGS[key]}\n{blocks[key]}"
             for n, key in enumerate(order)]
    user_message = "\n\n".join(parts)
    rendered, n_elided = render_events(window_events)
    first_ts = next((ev.timestamp for ev in window_events if ev.timestamp), None)
    last_ts = next((ev.timestamp for ev in reversed(window_events) if ev.timestamp), None)
    meta = {
        "window_id": window_id, "window_kind": window_kind, "session_id": session_id,
        "repo_id": session_row.get("repo_id"), "agent": session_row.get("agent"),
        "model": _model(window_events), "start_turn": start_turn, "end_turn": end_turn,
        "boundary_status": boundary_status, "event_count": len(window_events),
        "char_count": sum(ev.char_count for ev in window_events),
        "tool_use_count": sum(1 for ev in window_events if ev.turn_type == "tool_use"),
        "first_timestamp": first_ts, "last_timestamp": last_ts, "n_elided": n_elided,
        "n_user_prompts": sum(1 for ev in session_events
                              if ev.turn_type == "user_prompt" and not ev.is_continuation),
        "n_resets": sum(1 for ev in session_events if is_context_reset(ev)),
        "is_session_tail": _is_tail(window_events, session_events),
        "prescan_facts": len(prescan(window_events)), "rendered_chars": len(rendered),
        "block_order": list(order),
    }
    return EvidencePack(window_id=window_id, blocks=blocks, order=tuple(order),
                        user_message=user_message, meta=meta)

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--window", required=True, help="window_id to assemble evidence for")
    ap.add_argument("--db", default=DEFAULT_DB, help="candidate bundle (read-only)")
    ap.add_argument("--shuffle-seed", type=int, default=None,
                    help="permute the non-events blocks (second judging pass)")
    ap.add_argument("--json", action="store_true",
                    help="emit meta+blocks+user_message as stable-key JSON")
    args = ap.parse_args(argv)
    # CJK corpus + Windows GBK console raises UnicodeEncodeError mid-print.
    sys.stdout.reconfigure(encoding="utf-8")
    conn = open_bundle(args.db)
    pack = build_pack(conn, args.window, shuffle_seed=args.shuffle_seed)
    if args.json:
        print(json.dumps({"meta": pack.meta, "blocks": pack.blocks,
                          "user_message": pack.user_message},
                         ensure_ascii=False, indent=2, sort_keys=True))
    else:
        print(pack.user_message)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
