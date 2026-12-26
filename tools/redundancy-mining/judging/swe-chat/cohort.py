"""Materialise the judgment domain out of the candidate bundle.

The domain is every window holding at least one agent action (`tool_use >= 1`).
Windows with no agent action are outside the definition of redundancy -- they
are 23.7% of the candidate library and are kept here with `in_domain = 0` so
the excluded count stays reportable instead of silently vanishing.

Alongside the domain flag this records what every judgment record has to carry
(protocol §5.2): the window's timestamps, its harness, and its model stamp.
Model and timestamp are read per event, not per session, because the stamp only
appears on agent-side action events -- `tool_use` 94.3%, `assistant_response`
90.1%, everything else ~0.

Read-only on the source bundle. Idempotent: rerunning replaces rows in place,
so an interrupted build costs nothing.

Usage::

    py -3.13 cohort.py --db <candidates.sqlite> --out <dir>
    py -3.13 cohort.py --summary-only --out <dir>

Output is stable-key JSON on stdout.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
import time
from pathlib import Path

DEFAULT_DB = r"D:\work\auto_promotion\token_reduce\.tmp\swe-chat-full2\candidates.sqlite"
DEFAULT_OUT = r"D:\work\auto_promotion\token_reduce\.tmp\swe-chat-screening"
JUDGMENTS_DB = "judgments.sqlite"

# Four of the model strings in this corpus are not model names. They are kept
# verbatim in the row -- rewriting source values would be a lie -- but flagged
# so no per-model statistic silently counts them.
PLACEHOLDER_MODELS = frozenset({"<synthetic>", "exact-dodo", "huge-cougar",
                                "benchmark-feedback"})

SCHEMA = (
    """
    CREATE TABLE IF NOT EXISTS cohort_manifest (
        key TEXT PRIMARY KEY,
        value TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS session_meta (
        session_id TEXT PRIMARY KEY,
        agent TEXT,
        repo_id TEXT,
        created_at TEXT,
        canonical_checkpoint_pk TEXT,
        checkpoint_ids TEXT,
        primary_model TEXT,
        distinct_models INTEGER NOT NULL DEFAULT 0,
        model_event_count INTEGER NOT NULL DEFAULT 0
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS cohort (
        window_id TEXT PRIMARY KEY,
        window_kind TEXT NOT NULL,
        session_id TEXT NOT NULL,
        start_turn INTEGER,
        end_turn INTEGER,
        boundary_status TEXT,
        event_count INTEGER NOT NULL,
        char_count INTEGER NOT NULL,
        tool_use_count INTEGER NOT NULL,
        in_domain INTEGER NOT NULL,
        first_timestamp TEXT,
        last_timestamp TEXT,
        model TEXT,
        multi_model INTEGER NOT NULL DEFAULT 0,
        model_is_placeholder INTEGER NOT NULL DEFAULT 0
    )
    """,
    "CREATE INDEX IF NOT EXISTS cohort_domain ON cohort (in_domain, window_id)",
    "CREATE INDEX IF NOT EXISTS cohort_session ON cohort (session_id)",
)


def _log(msg: str, t0: float) -> None:
    print(f"[{time.time() - t0:6.1f}s] {msg}", file=sys.stderr, flush=True)


def _src_uri(path: str) -> str:
    return "file:" + Path(path).as_posix() + "?mode=ro"


def _primary(counter: dict[str, int]) -> tuple[str | None, int, int]:
    """Most-stamped model, how many distinct ones, how many stamped events.

    Ties break on the model name so the build is deterministic across runs.
    """
    if not counter:
        return None, 0, 0
    best = max(sorted(counter), key=lambda m: counter[m])
    return best, len(counter), sum(counter.values())


def build(db_path: str, out_dir: Path, t0: float) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    out = sqlite3.connect("file:" + (out_dir / JUDGMENTS_DB).as_posix(), uri=True)
    for stmt in SCHEMA:
        out.execute(stmt)
    out.commit()

    src = sqlite3.connect(_src_uri(db_path), uri=True)

    provenance = {}
    for key in ("run_identity_hash", "dataset_hash", "content_hash"):
        try:
            row = src.execute(f"SELECT {key} FROM run_manifest LIMIT 1").fetchone()
        except sqlite3.OperationalError:
            row = None
        if row:
            provenance[key] = row[0]

    windows = {}
    for wid, kind, sid, start, end, status, n_ev, n_ch in src.execute(
            'SELECT window_id, window_kind, session_id, start_turn, end_turn, '
            'boundary_status, event_count, char_count FROM "window"'):
        windows[wid] = [kind, sid, start, end, status, n_ev, n_ch]
    _log(f"windows: {len(windows)}", t0)

    # Pass 1 -- domain flag and the window's own time span. Timestamps are ISO
    # strings; MIN/MAX over them is lexicographic, which is only ordering-correct
    # within one UTC offset. That holds inside a session, which is the only
    # scope these two values are used in.
    tool_use, first_ts, last_ts = {}, {}, {}
    for wid, n_tool, lo, hi in src.execute("""
            SELECT we.window_id,
                   SUM(e.turn_type='tool_use'),
                   MIN(json_extract(e.source_json,'$.timestamp')),
                   MAX(json_extract(e.source_json,'$.timestamp'))
            FROM window_event we JOIN event e USING(event_id)
            GROUP BY 1"""):
        tool_use[wid] = n_tool or 0
        first_ts[wid], last_ts[wid] = lo, hi
    _log("pass 1 done (tool_use + time span)", t0)

    # Pass 2 -- model stamps per window. Every event belongs to exactly one
    # window in this schema, so summing windows by session also gives the
    # session-level stamp; no third scan is needed.
    per_window: dict[str, dict[str, int]] = {}
    per_session: dict[str, dict[str, int]] = {}
    for wid, model, n in src.execute("""
            SELECT we.window_id, json_extract(e.source_json,'$.model') AS m, COUNT(*)
            FROM window_event we JOIN event e USING(event_id)
            WHERE m IS NOT NULL AND m <> 'None' AND m <> ''
            GROUP BY 1, 2"""):
        per_window.setdefault(wid, {})[model] = n
        sid = windows[wid][1]
        counts = per_session.setdefault(sid, {})
        counts[model] = counts.get(model, 0) + n
    _log(f"pass 2 done (model stamps on {len(per_window)} windows)", t0)

    sessions = {}
    for (record_json,) in src.execute(
            "SELECT record_json FROM source_record WHERE source_table='sessions'"):
        d = json.loads(record_json)
        sid = d.get("session_id")
        if not sid:
            continue
        sessions[sid] = (d.get("agent") or "unknown", d.get("repo_id"),
                         d.get("created_at"), d.get("canonical_checkpoint_pk"),
                         d.get("checkpoint_ids"))
    src.close()

    session_rows = []
    for sid in {w[1] for w in windows.values()}:
        agent, repo, created, ckpt, ckpt_ids = sessions.get(
            sid, ("unknown", None, None, None, None))
        model, distinct, stamped = _primary(per_session.get(sid, {}))
        session_rows.append((sid, agent, repo, created, ckpt, ckpt_ids,
                             model, distinct, stamped))
    out.executemany(
        "INSERT OR REPLACE INTO session_meta VALUES (?,?,?,?,?,?,?,?,?)", session_rows)

    cohort_rows = []
    for wid, (kind, sid, start, end, status, n_ev, n_ch) in windows.items():
        n_tool = tool_use.get(wid, 0)
        counter = per_window.get(wid, {})
        model, distinct, _ = _primary(counter)
        if model is None:                      # fall back to the session stamp
            model = next((r[6] for r in session_rows if r[0] == sid), None)
        cohort_rows.append((
            wid, kind, sid, start, end, status, n_ev, n_ch, n_tool,
            1 if n_tool >= 1 else 0, first_ts.get(wid), last_ts.get(wid),
            model, 1 if distinct > 1 else 0,
            1 if model in PLACEHOLDER_MODELS else 0))
    out.executemany(
        "INSERT OR REPLACE INTO cohort VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", cohort_rows)

    manifest = {"source_db": str(Path(db_path)), "built_at_epoch": int(time.time()),
                **{f"source_{k}": v for k, v in provenance.items()}}
    out.executemany("INSERT OR REPLACE INTO cohort_manifest VALUES (?,?)",
                    [(k, str(v)) for k, v in manifest.items()])
    out.commit()
    summary = summarise(out)
    out.close()
    return summary


def summarise(conn: sqlite3.Connection) -> dict:
    one = lambda sql: conn.execute(sql).fetchone()[0]  # noqa: E731
    domain_kinds = dict(conn.execute(
        "SELECT window_kind, COUNT(*) FROM cohort WHERE in_domain=1 GROUP BY 1"))
    return {
        "windows_total": one("SELECT COUNT(*) FROM cohort"),
        "windows_by_kind": dict(conn.execute(
            "SELECT window_kind, COUNT(*) FROM cohort GROUP BY 1")),
        "domain_windows": one("SELECT COUNT(*) FROM cohort WHERE in_domain=1"),
        "domain_by_kind": domain_kinds,
        "excluded_zero_tool_use": one("SELECT COUNT(*) FROM cohort WHERE in_domain=0"),
        "domain_sessions": one(
            "SELECT COUNT(DISTINCT session_id) FROM cohort WHERE in_domain=1"),
        "domain_events": one(
            "SELECT COALESCE(SUM(event_count),0) FROM cohort WHERE in_domain=1"),
        "domain_with_model": one(
            "SELECT COUNT(*) FROM cohort WHERE in_domain=1 AND model IS NOT NULL"),
        "domain_placeholder_model": one(
            "SELECT COUNT(*) FROM cohort WHERE in_domain=1 AND model_is_placeholder=1"),
        "domain_multi_model": one(
            "SELECT COUNT(*) FROM cohort WHERE in_domain=1 AND multi_model=1"),
        "domain_missing_timestamp": one(
            "SELECT COUNT(*) FROM cohort WHERE in_domain=1 AND first_timestamp IS NULL"),
        "sessions_recorded": one("SELECT COUNT(*) FROM session_meta"),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--db", default=DEFAULT_DB, help="candidate bundle (read-only)")
    ap.add_argument("--out", default=DEFAULT_OUT, help="directory holding judgments.sqlite")
    ap.add_argument("--summary-only", action="store_true",
                    help="report an existing cohort without rebuilding")
    args = ap.parse_args(argv)

    out_dir = Path(args.out)
    t0 = time.time()
    if args.summary_only:
        conn = sqlite3.connect("file:" + (out_dir / JUDGMENTS_DB).as_posix() + "?mode=ro",
                               uri=True)
        summary = summarise(conn)
        conn.close()
    else:
        summary = build(args.db, out_dir, t0)
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
