"""Seventh machine check: the judge's own words must not contradict its R.

The six earlier gates verify that evidence is traceable and turns are legal;
none reads the judge's free-text `mechanism` against the R value the judge
filled. On 926 confirmed segments (measured 2026-08-06) 11.7% carry a
`mechanism` that explicitly says "this is not redundant" or "this produced new
information" while filling a confirming R; 12/12 manually checked samples were
true contradictions. Per the protocol's conservative direction, those segments
are downgraded to R0 / undecidable instead of staying in the main delivery set.

Two modes:

- ``--report`` -- read-only rates over judgments.sqlite, scoped by prompt_hash.
  `refuted_detector_fire_rate` is the sanity control that the detector has not
  drifted: the same mechanism detection, R-restriction ignored, on
  status='refuted' segments. Refuted means "not redundant", so the judge saying
  so is normal and the rate should be high (measured ~21%); a rate near zero
  would mean the detector no longer fires where it should.
- ``--apply`` -- writes. Downgrades every hit segment: gate flag
  `mechanism_contradicts`, R -> "R0", status -> "undecidable", and the original
  R preserved in a new `R_before_gate` column (added once; skipped on rerun).
  Only run AFTER the judging task has finished -- a concurrent writer would
  race the UPDATE. A large judgments.sqlite-wal is reported as a warning but
  does not stop the run.

Pure stdlib, read-only on the bundle, no product imports. Usage::

    py -3.13 contradiction_gate.py --report [--out DIR] [--hash H]
    py -3.13 contradiction_gate.py --apply  [--out DIR] [--hash H]
"""

from __future__ import annotations

import argparse
import json
import re
import sqlite3
import sys
from pathlib import Path

DEFAULT_OUT = r"D:\work\auto_promotion\token_reduce\.tmp\swe-chat-screening"
JUDGMENTS_DB = "judgments.sqlite"
CURRENT_HASH = "e7f4cd61a7c71cbe"
CONFIRMED_R = ("R1", "R2", "R3", "R4")
FLAG = "mechanism_contradicts"

# Three measured regexes; use verbatim -- the false-positive/negative split
# they produce was calibrated on the 926-segment sample.
DENIAL = re.compile(
    r"not redundant|no redundant|not a repetition|not a repeat|isn't redundant"
    r"|不是冗余|不算冗余|非冗余|不属于冗余|不构成冗余", re.IGNORECASE)
NEWNESS = re.compile(
    r"produced? new (information|state|insight)|provides? new (information|insight)"
    r"|providing new (information|insight)|gathered new (information|insight)"
    r"|产生了新的|提供了新的|获得了新的", re.IGNORECASE)
NEGATION = re.compile(
    r"\b(not|no|never|without|neither|nor|didn't|did not|does not|doesn't)\b"
    r"|没有|未|无|不曾|并未", re.IGNORECASE)


def _detect(mechanism) -> str | None:
    """Mechanism-side detection, R-agnostic (feeds the refuted control)."""
    text = "" if mechanism is None else str(mechanism)
    if DENIAL.search(text):
        return "denial"
    # 30-char negation lookahead: without it, "did not produce new information"
    # / "没有产生新的信息" -- which are *correct* R1 descriptions -- counted as
    # contradictions and tripled the false-positive rate.
    for m in NEWNESS.finditer(text):
        window = text[max(0, m.start() - 30):m.start()]
        if not NEGATION.search(window):
            return "unnegated_newness"
    return None


def contradicts(mechanism, R) -> str | None:
    """`"denial"` / `"unnegated_newness"` when `mechanism` contradicts R, else None.

    Only a confirming R (R1..R4) can be contradicted; an undecidable or
    refuted R never is, so the predicate is inert off the confirmed set.
    """
    if R not in CONFIRMED_R:
        return None
    return _detect(mechanism)


def _loads(text, default):
    if text is None:
        return default
    try:
        return json.loads(text)
    except ValueError:
        return default


def report(conn, h: str) -> dict:
    rows = conn.execute("SELECT window_id, pass_no, seg_index, R, status, mechanism"
                        " FROM segment WHERE prompt_hash=?", (h,)).fetchall()
    confirmed = [r for r in rows if r[4] == "confirmed"]
    n_conf = len(confirmed)
    kinds = [k for r in confirmed if (k := contradicts(r[5], r[3])) is not None]
    n_hit = len(kinds)

    by_R, by_pass = {}, {}
    for R in sorted({r[3] for r in confirmed}):
        group = [r for r in confirmed if r[3] == R]
        n = len(group)
        hit = sum(1 for r in group if contradicts(r[5], r[3]) is not None)
        by_R[R] = round(hit / n, 4) if n else None
    for p in sorted({r[1] for r in confirmed}):
        group = [r for r in confirmed if r[1] == p]
        n = len(group)
        hit = sum(1 for r in group if contradicts(r[5], r[3]) is not None)
        by_pass[str(p)] = round(hit / n, 4) if n else None

    refuted = [r for r in rows if r[4] == "refuted"]
    n_ref = len(refuted)
    ref_fire = sum(1 for r in refuted if _detect(r[5]) is not None)

    return {
        "prompt_hash": h,
        "confirmed_segments": n_conf,
        "contradicting": n_hit,
        "contradiction_rate": round(n_hit / n_conf, 4) if n_conf else None,
        "by_kind": {"denial": kinds.count("denial"),
                    "unnegated_newness": kinds.count("unnegated_newness")},
        "by_R": by_R,
        "by_pass_no": by_pass,
        "refuted_detector_fire_rate": round(ref_fire / n_ref, 4) if n_ref else None,
    }


def apply_gate(conn, h: str) -> dict:
    rows = conn.execute("SELECT window_id, pass_no, seg_index, R, mechanism, gate_flags"
                        " FROM segment WHERE prompt_hash=?", (h,)).fetchall()
    changes = []
    for w, p, idx, R, mechanism, flags_json in rows:
        if contradicts(mechanism, R) is None:
            continue
        flags = _loads(flags_json, [])
        if not isinstance(flags, list):
            flags = []
        if FLAG not in flags:
            flags.append(FLAG)
        changes.append((w, p, idx, R,
                        json.dumps(flags, ensure_ascii=False, sort_keys=True)))

    if not changes:
        return {"prompt_hash": h, "contradicting_segments": 0, "changed_rows": 0}

    # One transaction: the ALTER and every UPDATE land together or not at all.
    conn.execute("BEGIN")
    try:
        cols = [row[1] for row in conn.execute("PRAGMA table_info(segment)")]
        column_added = False
        if "R_before_gate" not in cols:
            conn.execute("ALTER TABLE segment ADD COLUMN R_before_gate TEXT")
            column_added = True
        for w, p, idx, R, flags_json in changes:
            conn.execute("UPDATE segment SET R='R0', status='undecidable',"
                         " gate_flags=?, R_before_gate=? WHERE window_id=? AND pass_no=?"
                         " AND prompt_hash=? AND seg_index=?",
                         (flags_json, R, w, p, h, idx))
        conn.execute("COMMIT")
    except Exception:
        conn.execute("ROLLBACK")
        raise
    return {"prompt_hash": h, "contradicting_segments": len(changes),
            "changed_rows": len(changes), "R_before_gate_column_added": column_added}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--report", action="store_true",
                    help="read-only contradiction rates over judgments.sqlite")
    ap.add_argument("--apply", action="store_true",
                    help="downgrade contradicting segments to R0/undecidable; "
                         "run only after the judging task has finished")
    ap.add_argument("--out", default=DEFAULT_OUT, help="directory holding judgments.sqlite")
    ap.add_argument("--hash", default=CURRENT_HASH, help="prompt_hash to scope to")
    args = ap.parse_args(argv)
    if args.report == args.apply:
        ap.error("need exactly one of --report / --apply")
    # CJK corpus + Windows GBK console raises UnicodeEncodeError mid-print.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    out_dir = Path(args.out)
    if args.apply:
        # Check before opening the write connection so an in-flight judge is
        # caught, not raced. Warning only -- the run still proceeds.
        wal = out_dir / "judgments.sqlite-wal"
        if wal.exists() and wal.stat().st_size > 1024 * 1024:
            print(f"warning: {wal.name} is {wal.stat().st_size} bytes -- a judging "
                  "task may still be writing; continuing anyway", file=sys.stderr)
        conn = sqlite3.connect("file:" + (out_dir / JUDGMENTS_DB).as_posix(),
                               uri=True, isolation_level=None)
        result = apply_gate(conn, args.hash)
    else:
        conn = sqlite3.connect("file:" + (out_dir / JUDGMENTS_DB).as_posix()
                               + "?mode=ro", uri=True, isolation_level=None)
        result = report(conn, args.hash)
    try:
        print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    finally:
        conn.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
