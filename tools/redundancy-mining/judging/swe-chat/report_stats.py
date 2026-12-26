"""The report numbers the other scripts cannot produce.

`export_deliverables.py` gives rates and distributions, `preflight_report.py`
gives agreement and cost, `contradiction_gate.py --report` gives machine check
7. Two things in `SWE-chat/二轮挖掘报告.md` come from neither:

- section 3's confidence intervals and the candidate-vs-control test. A ratio
  of two point estimates is not a finding when the control arm holds 771
  windows and 8 hits, so the interval has to be stated. Wilson score intervals
  (they behave at small counts, unlike the normal approximation) and a
  two-sided Fisher exact test.
- section 8's signal-effectiveness table: the realised precision of each
  round-one recall rule, which only exists once every window is judged. This
  is what demoting the funnel from gate to analysis buys.

Reads the bundle (`candidates.sqlite`, for `window_signal`) and the judgment
store, both read-only, plus the exported main set. Pure stdlib, no network.

Usage::

    py -3.13 report_stats.py [--bundle DB] [--out DIR] [--dest DIR]

Output is stable-key JSON on stdout.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sqlite3
import sys
from collections import Counter
from math import comb
from pathlib import Path

DEFAULT_BUNDLE = (r"D:\work\auto_promotion\token_reduce\.tmp\swe-chat-full2"
                  r"\candidates.sqlite")
DEFAULT_OUT = r"D:\work\auto_promotion\token_reduce\.tmp\swe-chat-screening"
JUDGMENTS_DB = "judgments.sqlite"
MAIN_CSV = "redundant_segments.csv"


def wilson(k: int, n: int, z: float = 1.96) -> list[float] | None:
    """95% score interval as percentages. Normal approximation would put the
    control arm's lower bound below zero at 8/771."""
    if not n:
        return None
    p = k / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(100 * max(0.0, centre - half), 3),
            round(100 * min(1.0, centre + half), 3)]


def fisher_two_sided(a: int, b: int, c: int, d: int) -> float:
    """Sum the hypergeometric probability over every table no more probable
    than the observed one -- the conventional two-sided convention."""
    n = a + b + c + d
    r1, r2, c1 = a + b, c + d, a + c

    def prob(x: int) -> float:
        return (comb(r1, x) * comb(r2, c1 - x)) / comb(n, c1)

    observed = prob(a)
    lo, hi = max(0, c1 - r2), min(r1, c1)
    return sum(prob(x) for x in range(lo, hi + 1)
               if prob(x) <= observed * (1 + 1e-9))


def _main_set_windows(dest: Path) -> set[str]:
    """From the export, not from SQL.

    The main set is the conjunction -- confirmed in BOTH passes and paired by
    overlapping member_turns -- which no single-table query expresses. Asking
    SQL for "confirmed in either pass" returns 2,032 windows against the real
    556 and inflates every precision below by roughly 3.6x.
    """
    with open(dest / MAIN_CSV, encoding="utf-8-sig") as fh:
        return {row["window_id"] for row in csv.DictReader(fh)}


def headline(conn, main_windows: set[str]) -> dict:
    domain = dict(conn.execute(
        "SELECT window_id, window_kind FROM cohort WHERE in_domain=1"))
    totals = Counter(domain.values())
    hits = Counter(domain[w] for w in main_windows if w in domain)
    out = {}
    for kind in ("candidate", "control"):
        k, n = hits.get(kind, 0), totals.get(kind, 0)
        out[kind] = {"windows_with_redundancy": k, "domain_windows": n,
                     "pct": round(100 * k / n, 3) if n else None,
                     "wilson95_pct": wilson(k, n)}
    ck, cn = hits.get("candidate", 0), totals.get("candidate", 0)
    tk, tn = hits.get("control", 0), totals.get("control", 0)
    if cn and tn and tk:
        out["ratio_point_estimate"] = round((ck / cn) / (tk / tn), 2)
        out["fisher_two_sided_p"] = fisher_two_sided(ck, cn - ck, tk, tn - tk)
    return out


def signal_precision(bundle, conn, main_windows: set[str]) -> dict:
    """Realised precision per round-one recall rule, over candidate windows."""
    tables = {r[0] for r in bundle.execute(
        "SELECT name FROM sqlite_master WHERE type='table'")}
    if "window_signal" not in tables:
        return {"error": "bundle has no window_signal table"}
    domain = {w for (w,) in conn.execute(
        "SELECT window_id FROM cohort WHERE in_domain=1"
        " AND window_kind='candidate'")}
    # DISTINCT: a window fires the same rule once per matching turn, and the
    # raw row count for R6 exceeded the size of the whole domain.
    recalled, hit = Counter(), Counter()
    for w, rule in bundle.execute(
            "SELECT DISTINCT window_id, rule_id FROM window_signal"):
        if w not in domain:
            continue
        recalled[rule] += 1
        if w in main_windows:
            hit[rule] += 1
    base = len(main_windows & domain) / len(domain) if domain else None
    rows = []
    for rule, n in recalled.most_common():
        k = hit.get(rule, 0)
        p = k / n if n else None
        rows.append({"rule": rule, "windows_recalled": n, "in_main_set": k,
                     "precision_pct": round(100 * p, 2) if p is not None else None,
                     "vs_base_rate": round(p / base, 2)
                     if p is not None and base else None})
    return {"candidate_domain_windows": len(domain),
            "candidate_main_set_windows": len(main_windows & domain),
            "base_rate_pct": round(100 * base, 3) if base else None,
            "by_rule": rows}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--bundle", default=DEFAULT_BUNDLE,
                    help="candidates.sqlite, opened read-only")
    ap.add_argument("--out", default=DEFAULT_OUT,
                    help="directory holding judgments.sqlite")
    ap.add_argument("--dest", default=None,
                    help="deliverables directory (default <out>/deliverables)")
    args = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    out_dir = Path(args.out)
    dest = Path(args.dest) if args.dest else out_dir / "deliverables"
    main_windows = _main_set_windows(dest)
    conn = sqlite3.connect(
        "file:" + (out_dir / JUDGMENTS_DB).as_posix() + "?mode=ro", uri=True)
    bundle = sqlite3.connect(
        "file:" + Path(args.bundle).as_posix() + "?mode=ro", uri=True)
    try:
        result = {"main_set_windows": len(main_windows),
                  "headline": headline(conn, main_windows),
                  "signal_precision": signal_precision(bundle, conn, main_windows)}
    finally:
        conn.close()
        bundle.close()
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
