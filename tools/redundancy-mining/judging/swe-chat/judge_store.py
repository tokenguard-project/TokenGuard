"""Storage layer for the redundancy-judging run.

Everything judged lands in `judgments.sqlite`, the file `cohort.py` writes;
its three cohort tables stay untouched alongside the four here. Only
`CREATE TABLE IF NOT EXISTS` -- a resumed run opens the file and sees exactly
what the last one left.

`already_judged` returns every `(window_id, pass_no)` already billed, scoped
by `prompt_hash`, so a protocol change invalidates everything automatically
and an interrupted run resumed issues zero duplicate billable calls.

Rows are written with `INSERT OR REPLACE`, so rerunning a window repays
rather than errors; missing keys stay NULL instead of killing the run.
List/dict fields become compact JSON with sorted keys; booleans become 0/1.

Usage::

    py -3.13 judge_store.py --init [--out DIR]
    py -3.13 judge_store.py --summary [--out DIR]

Output is stable-key JSON on stdout.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_OUT = r"D:\work\auto_promotion\token_reduce\.tmp\swe-chat-screening"
JUDGMENTS_DB = "judgments.sqlite"

SCHEMA = (
    """
    CREATE TABLE IF NOT EXISTS judgment_call (
        window_id TEXT NOT NULL, pass_no INTEGER NOT NULL, prompt_hash TEXT NOT NULL,
        protocol_version TEXT, model TEXT, temperature REAL, judged_at TEXT, latency_ms INTEGER,
        input_tokens INTEGER, output_tokens INTEGER, cache_hit_tokens INTEGER,
        n_retries INTEGER, parse_ok INTEGER, rejected INTEGER, reject_reasons TEXT,
        g0 TEXT, g0_evidence TEXT, intent_checklist TEXT,
        no_redundancy_reason TEXT, segmentation_note TEXT, n_segments INTEGER, raw_response TEXT,
        PRIMARY KEY (window_id, pass_no, prompt_hash))
    """,
    """
    CREATE TABLE IF NOT EXISTS segment (
        window_id TEXT NOT NULL, pass_no INTEGER NOT NULL, prompt_hash TEXT NOT NULL,
        seg_index INTEGER NOT NULL,
        span_start INTEGER, span_end INTEGER, member_turns TEXT, origin_node TEXT,
        R TEXT, B TEXT, C TEXT, demand_reason TEXT, demand_reason_note TEXT,
        exemption_expired TEXT, D TEXT, harm_cooccurred INTEGER, status TEXT,
        evidence TEXT, evidence_turns TEXT, mechanism TEXT, missing_evidence TEXT,
        gate_flags TEXT, matches_raw_trace INTEGER,
        kappa_emit REAL, kappa_carry REAL, kappa_carry_cost_1_0 REAL, kappa_carry_cost_0_1 REAL,
        n_after INTEGER, trivial INTEGER, trivial_at TEXT,
        session_id TEXT, repo_id TEXT, agent TEXT, model_stamp TEXT,
        first_timestamp TEXT, last_timestamp TEXT,
        PRIMARY KEY (window_id, pass_no, prompt_hash, seg_index))
    """,
    """
    CREATE TABLE IF NOT EXISTS parse_failure (
        window_id TEXT NOT NULL, pass_no INTEGER NOT NULL, prompt_hash TEXT NOT NULL,
        attempt INTEGER NOT NULL, failed_at TEXT, reason TEXT, raw_response TEXT,
        PRIMARY KEY (window_id, pass_no, prompt_hash, attempt))
    """,
    """
    CREATE TABLE IF NOT EXISTS run_log (
        logged_at TEXT NOT NULL, key TEXT NOT NULL, value TEXT,
        PRIMARY KEY (logged_at, key))
    """,
    "CREATE INDEX IF NOT EXISTS segment_status ON segment (status, R)",
)

CALL_COLUMNS = (
    "window_id", "pass_no", "prompt_hash", "protocol_version", "model",
    "temperature", "judged_at", "latency_ms", "input_tokens", "output_tokens",
    "cache_hit_tokens", "n_retries", "parse_ok", "rejected", "reject_reasons",
    "g0", "g0_evidence", "intent_checklist", "no_redundancy_reason",
    "segmentation_note", "n_segments", "raw_response",
)

SEGMENT_COLUMNS = (
    "window_id", "pass_no", "prompt_hash", "seg_index",
    "span_start", "span_end", "member_turns", "origin_node",
    "R", "B", "C", "demand_reason", "demand_reason_note",
    "exemption_expired", "D", "harm_cooccurred", "status",
    "evidence", "evidence_turns", "mechanism", "missing_evidence",
    "gate_flags", "matches_raw_trace",
    "kappa_emit", "kappa_carry", "kappa_carry_cost_1_0", "kappa_carry_cost_0_1",
    "n_after", "trivial", "trivial_at",
    "session_id", "repo_id", "agent", "model_stamp",
    "first_timestamp", "last_timestamp",
)


def _ready(value):
    """Pack one caller value into a sqlite value.

    Lists/dicts become compact JSON with sorted keys; booleans 0/1. Missing
    keys are the caller's problem (`row.get`), which leaves NULL.
    """
    if isinstance(value, bool):
        return 1 if value else 0
    if isinstance(value, (list, dict, tuple)):
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    return value


def open_store(out_dir: str | Path = DEFAULT_OUT) -> sqlite3.Connection:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect("file:" + (out_dir / JUDGMENTS_DB).as_posix(), uri=True)
    for stmt in SCHEMA:
        conn.execute(stmt)
    # A run of tens of thousands of calls commits per window; the default
    # fsync-per-commit would dominate the wall clock.
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.commit()
    return conn


def already_judged(conn, prompt_hash: str) -> set[tuple[str, int]]:
    rows = conn.execute("SELECT window_id, pass_no FROM judgment_call WHERE prompt_hash = ?",
                        (prompt_hash,)).fetchall()
    return {(w, p) for w, p in rows}


def select_domain(conn, *, kind: str | None = None) -> list[tuple[str, str]]:
    sql = ("SELECT window_id, window_kind FROM cohort WHERE in_domain=1"
           + (" AND window_kind=?" if kind is not None else "")
           + " ORDER BY window_id")
    args = () if kind is None else (kind,)
    return [(w, k) for w, k in conn.execute(sql, args)]


def write_call(conn, row: dict) -> None:
    conn.execute("INSERT OR REPLACE INTO judgment_call VALUES (" + ",".join("?" * len(CALL_COLUMNS)) + ")",
                 [_ready(row.get(c)) for c in CALL_COLUMNS])
    conn.commit()


def write_segments(conn, window_id, pass_no, prompt_hash, segments: list[dict]) -> None:
    rows = []
    for i, seg in enumerate(segments):
        full = dict(seg)                 # caller rows carry only the segment's own fields
        full["window_id"] = window_id
        full["pass_no"] = pass_no
        full["prompt_hash"] = prompt_hash
        full["seg_index"] = i            # numbered from 0 in list order
        rows.append([_ready(full.get(c)) for c in SEGMENT_COLUMNS])
    conn.executemany("INSERT OR REPLACE INTO segment VALUES (" + ",".join("?" * len(SEGMENT_COLUMNS)) + ")",
                     rows)
    conn.commit()


def write_parse_failure(conn, window_id, pass_no, prompt_hash, attempt, reason, raw) -> None:
    conn.execute("INSERT OR REPLACE INTO parse_failure VALUES (?,?,?,?,?,?,?)",
                 (window_id, pass_no, prompt_hash, attempt,
                  datetime.now(timezone.utc).isoformat(), reason, raw))
    conn.commit()


def log(conn, key: str, value) -> None:
    if not isinstance(value, str):
        value = json.dumps(value, ensure_ascii=False, sort_keys=True)
    conn.execute("INSERT INTO run_log VALUES (?,?,?)",
                 (datetime.now(timezone.utc).isoformat(), key, value))
    conn.commit()


def summary(conn) -> dict:
    one = lambda sql: conn.execute(sql).fetchone()[0]  # noqa: E731
    return {
        "calls": one("SELECT COUNT(*) FROM judgment_call"),
        "calls_by_pass": dict(conn.execute("SELECT pass_no, COUNT(*) FROM judgment_call GROUP BY 1 ORDER BY 1")),
        "segments": one("SELECT COUNT(*) FROM segment"),
        "confirmed": one("SELECT COUNT(*) FROM segment WHERE status='confirmed'"),
        "refuted": one("SELECT COUNT(*) FROM segment WHERE status='refuted'"),
        "undecidable": one("SELECT COUNT(*) FROM segment WHERE status='undecidable'"),
        "rejected_calls": one("SELECT COUNT(*) FROM judgment_call WHERE rejected=1"),
        "parse_failures": one("SELECT COUNT(*) FROM parse_failure"),
        "windows_judged": one("SELECT COUNT(DISTINCT window_id) FROM judgment_call"),
        # Passes are numbered 1 and 2, not 0 and 1 -- the earlier filter matched
        # nothing and reported 0 for a run where every window had both.
        "windows_both_passes": one("SELECT COUNT(*) FROM (SELECT window_id FROM judgment_call "
                                   "WHERE pass_no IN (1,2) GROUP BY 1 "
                                   "HAVING COUNT(DISTINCT pass_no)=2)"),
        "domain_windows": one("SELECT COUNT(*) FROM cohort WHERE in_domain=1"),
        "input_tokens": one("SELECT COALESCE(SUM(input_tokens),0) FROM judgment_call"),
        "output_tokens": one("SELECT COALESCE(SUM(output_tokens),0) FROM judgment_call"),
        "cache_hit_tokens": one("SELECT COALESCE(SUM(cache_hit_tokens),0) FROM judgment_call"),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--init", action="store_true", help="create the tables, print the summary")
    ap.add_argument("--summary", action="store_true", help="report an existing store")
    ap.add_argument("--out", default=DEFAULT_OUT, help="directory holding judgments.sqlite")
    args = ap.parse_args(argv)
    if args.init == args.summary:
        ap.error("need exactly one of --init / --summary")
    # CJK corpus + GBK Windows console would raise UnicodeEncodeError mid-print.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    out_dir = Path(args.out)
    if args.summary:
        conn = sqlite3.connect("file:" + (out_dir / JUDGMENTS_DB).as_posix() + "?mode=ro", uri=True)
    else:
        conn = open_store(out_dir)
    try:
        result = summary(conn)
    finally:
        conn.close()
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
