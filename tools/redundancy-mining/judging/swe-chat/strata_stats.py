"""Stratified redundancy rates by month, model, model family, and harness.

The 8.4 meeting required the mined data to be stamped with timestamps and the
model name, so the time distribution can be analysed and "does the head model
also carry redundancy" can be answered. This script re-reads the completed
judgments and gives per-stratum hit rates with Wilson 95% intervals, instead
of one pooled point estimate.

Honest limitation: the in-domain library holds almost no windows whose primary
model is not Anthropic, so "redundancy exists across vendors too" does not
hold on this library. Only the Claude-family strata carry weight here; the
cross-vendor claim belongs to the AgentRx line.

Reads judgments.sqlite (cohort + session_meta) and the exported main set, all
read-only. Pure stdlib, no network.

Usage::

    py -3.13 strata_stats.py [--out DIR] [--dest DIR]

Output is stable-key JSON on stdout; a self-check failure exits 1.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from pathlib import Path

from report_stats import wilson, _main_set_windows, DEFAULT_OUT, JUDGMENTS_DB


def _rows(conn) -> list[dict]:
    """In-domain windows joined with session_meta, month collapsed to YYYY-MM."""
    cur = conn.execute(
        "SELECT c.window_id, c.window_kind, substr(c.first_timestamp,1,7) AS month,"
        " c.model, c.multi_model, c.model_is_placeholder, s.agent"
        " FROM cohort c LEFT JOIN session_meta s ON s.session_id = c.session_id"
        " WHERE c.in_domain=1")
    cols = [d[0] for d in cur.description]
    out = []
    for row in cur.fetchall():
        r = dict(zip(cols, row))
        if not r["month"]:
            r["month"] = "unknown"
        if r["agent"] is None:
            r["agent"] = "unknown"
        out.append(r)
    return out


PLACEHOLDER_FAMILY = "placeholder"


def _family(model, is_placeholder=False) -> str:
    """Cluster model strings across versions so strata have weight.

    Placeholders get their own bucket rather than falling through to "other":
    all 45 of them landed there, so "other = 8.9%" read as a real vendor's
    rate when it was four non-model strings.
    """
    if is_placeholder:
        return PLACEHOLDER_FAMILY
    if not model:
        return "unstamped"
    m = model.lower()
    if "opus" in m:
        return "claude-opus"
    if "sonnet" in m:
        return "claude-sonnet"
    if "haiku" in m:
        return "claude-haiku"
    if "claude" in m:
        return "claude-other"
    if "glm" in m:
        return "glm"
    if "gpt" in m or "codex" in m:
        return "gpt"
    if "gemini" in m:
        return "gemini"
    return "other"


def _stratum_row(stratum, n, k) -> dict:
    return {"stratum": stratum, "domain_windows": n, "windows_with_redundancy": k,
            "pct": round(100 * k / n, 3) if n else None, "wilson95_pct": wilson(k, n)}


def tabulate(rows, main_windows, key_fn, min_n=0) -> list[dict]:
    """Group by key_fn(row); strata under min_n fold into one trailing row."""
    groups = {}
    for r in rows:
        key = key_fn(r)
        n, k = groups.get(key, (0, 0))
        groups[key] = (n + 1, k + (1 if r["window_id"] in main_windows else 0))
    out, merged_n, merged_k, merged = [], 0, 0, 0
    for key, (n, k) in groups.items():
        if min_n and n < min_n:
            merged += 1
            merged_n += n
            merged_k += k
        else:
            out.append(_stratum_row(key, n, k))
    out.sort(key=lambda d: d["domain_windows"], reverse=True)
    if merged:
        out.append(_stratum_row(f"(其它 {merged} 层合计, n<{min_n})", merged_n, merged_k))
    return out


def _check(result) -> tuple[dict, list[dict]]:
    """(self_check, failures). Failures carry expected/actual for stderr."""
    cdw = result["candidate_domain_windows"]
    cmw = result["candidate_main_windows"]
    checks, failures = {}, []
    for table in ("by_month", "by_model_family", "by_harness"):
        n_sum = sum(r["domain_windows"] for r in result[table])
        k_sum = sum(r["windows_with_redundancy"] for r in result[table])
        checks[table] = {"n_ok": n_sum == cdw, "k_ok": k_sum == cmw}
        if n_sum != cdw:
            failures.append({"table": table, "metric": "n", "expected": cdw, "actual": n_sum})
        if k_sum != cmw:
            failures.append({"table": table, "metric": "k", "expected": cmw, "actual": k_sum})
    table = "by_model"
    n_sum = sum(r["domain_windows"] for r in result[table])
    k_sum = sum(r["windows_with_redundancy"] for r in result[table])
    # Placeholders are excluded from by_model, so its n sum may be short by
    # exactly the placeholder count; any other shortfall is a bug.
    n_ok = cdw - n_sum == result["coverage"]["model_placeholder"]
    k_ok = k_sum <= cmw
    checks[table] = {"n_ok": n_ok, "k_ok": k_ok}
    if not n_ok:
        failures.append({"table": table, "metric": "n",
                         "expected": cdw - result["coverage"]["model_placeholder"],
                         "actual": n_sum})
    if not k_ok:
        failures.append({"table": table, "metric": "k", "expected": f"<= {cmw}",
                         "actual": k_sum})
    return checks, failures


def strata(conn, dest) -> dict:
    # The main set is the conjunction of both passes' confirmations, which no
    # single-table SQL expresses -- read it from the export like every script.
    main_windows = _main_set_windows(dest)
    rows = _rows(conn)
    candidates = [r for r in rows if r["window_kind"] == "candidate"]
    controls = [r for r in rows if r["window_kind"] == "control"]
    candidate_main = sum(1 for r in candidates if r["window_id"] in main_windows)
    control_main = sum(1 for r in controls if r["window_id"] in main_windows)

    coverage = {
        "month_unknown": sum(1 for r in candidates if r["month"] == "unknown"),
        "model_null": sum(1 for r in candidates if r["model"] is None),
        "model_placeholder": sum(1 for r in candidates if r["model_is_placeholder"]),
        "multi_model": sum(1 for r in candidates if r["multi_model"]),
    }
    # Four corpus strings read as model names but are not; dropping them here
    # (counted above) keeps a fake stratum from getting its own interval.
    unplaceheld = [r for r in candidates if not r["model_is_placeholder"]]

    result = {
        "arm": "candidate",
        "candidate_domain_windows": len(candidates),
        "candidate_main_windows": candidate_main,
        "control_domain_windows": len(controls),
        "control_main_windows": control_main,
        "by_month": tabulate(candidates, main_windows, lambda r: r["month"], 0),
        "by_model_family": tabulate(
            candidates, main_windows,
            lambda r: _family(r["model"], r["model_is_placeholder"]), 0),
        "by_model": tabulate(unplaceheld, main_windows, lambda r: r["model"], 30),
        "by_harness": tabulate(candidates, main_windows, lambda r: r["agent"], 20),
        "coverage": coverage,
        "self_check": {},
    }
    result["self_check"], _ = _check(result)
    return result


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=DEFAULT_OUT,
                    help="directory holding judgments.sqlite")
    ap.add_argument("--dest", default=None,
                    help="deliverables directory (default <out>/deliverables)")
    args = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    out_dir = Path(args.out)
    dest = Path(args.dest) if args.dest else out_dir / "deliverables"
    conn = sqlite3.connect(
        "file:" + (out_dir / JUDGMENTS_DB).as_posix() + "?mode=ro", uri=True)
    try:
        result = strata(conn, dest)
    finally:
        conn.close()
    _, failures = _check(result)
    # Print the tables either way. A failing self-check means a stratum is
    # missing or double-counted, and the only way to see which one is to read
    # the tables; suppressing them leaves the exit code and nothing to debug.
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    for f in failures:
        print(f"self-check failed: {f['table']}.{f['metric']}: "
              f"expected {f['expected']}, got {f['actual']}", file=sys.stderr)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
