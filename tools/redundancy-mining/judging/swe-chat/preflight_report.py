"""Diagnostic report over a judged slice of the domain: the numbers that
decide "adjust the prompt or keep going". Read-only over judgments.sqlite,
scoped to one prompt_hash so preflight rows from retired protocols never mix
in. No product imports, no network.

Usage::

    py -3.13 preflight_report.py [--hash H] [--out DIR]

Output is stable-key JSON on stdout. Definitions that involve a choice:

- undecidable_share: segments with status='undecidable' over all stored
  segments of the pass (machine-check downgrades included -- they were
  coerced to R0 before storage). The protocol's 30% review threshold.
- window verdict: a pass "confirms" a window when it stored >= 1 segment
  with status='confirmed'.
- main-set window: BOTH passes confirm, with >= 1 confirmed, C1, non-trivial
  segment in each whose member_turns overlap across passes (the protocol's
  两判都 confirmed ∧ C1 ∧ 非 trivial, operationalised at window level).
- boundary_jaccard: per window, union of confirmed segments' member_turns in
  pass 1 vs pass 2 (empty-vs-empty counts as agreement 1.0 and is excluded
  from the quartiles, matching the preflight computation).
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from collections import Counter
from pathlib import Path

DEFAULT_OUT = r"D:\work\auto_promotion\token_reduce\.tmp\swe-chat-screening"
JUDGMENTS_DB = "judgments.sqlite"
CURRENT_HASH = "e7f4cd61a7c71cbe"
KAPPA_MIN_GRID = (0, 200, 1000, 5000)


def _pct(vals, p):
    vals = sorted(v for v in vals if v is not None)
    if not vals:
        return None
    r = p * (len(vals) - 1)
    lo = int(r)
    if lo >= len(vals) - 1:
        return vals[-1]
    return vals[lo] + (vals[lo + 1] - vals[lo]) * (r - lo)


def _jaccard(a: set, b: set):
    if not a and not b:
        return None                     # both empty: no boundary to compare
    return len(a & b) / len(a | b)


def _loads(text, default):
    if text is None:
        return default
    try:
        return json.loads(text)
    except ValueError:
        return default


def report(conn, h: str) -> dict:
    q = lambda sql, *a: conn.execute(sql, a).fetchall()  # noqa: E731

    # ---- volume ----------------------------------------------------------
    calls = q("SELECT window_id, pass_no, rejected, parse_ok, n_retries, n_segments,"
              " input_tokens, output_tokens, cache_hit_tokens, latency_ms, judged_at"
              " FROM judgment_call WHERE prompt_hash=?", h)
    windows = {}
    for w, p, *_rest in calls:
        windows.setdefault(w, set()).add(p)
    both = {w for w, ps in windows.items() if ps >= {1, 2}}
    kind = dict(q("SELECT window_id, window_kind FROM cohort"))
    domain_by_kind = Counter(k for _w, k in
                             q("SELECT window_id, window_kind FROM cohort WHERE in_domain=1"))
    judged_by_kind = Counter(kind.get(w, "?") for w in windows)

    vol = {
        "prompt_hash": h,
        "calls": len(calls),
        "windows": len(windows),
        "windows_both_passes": len(both),
        "windows_single_pass": len(windows) - len(both),
        "judged_by_kind": dict(judged_by_kind),
        "domain_by_kind": dict(domain_by_kind),
        "rejected_calls": sum(c[2] or 0 for c in calls),
        "parse_failure_rows": q("SELECT COUNT(*) FROM parse_failure WHERE prompt_hash=?",
                                h)[0][0],
        "retries_total": sum(c[4] or 0 for c in calls),
    }

    # ---- cost & throughput ----------------------------------------------
    inp = [c[6] or 0 for c in calls]
    out = [c[7] or 0 for c in calls]
    hit = [c[8] or 0 for c in calls]
    lat = [c[9] for c in calls if c[9] is not None]
    stamps = sorted(c[10] for c in calls if c[10])
    cost = {
        "input_tokens": sum(inp), "output_tokens": sum(out),
        "cache_hit_tokens": sum(hit),
        "cache_hit_rate": round(sum(hit) / sum(inp), 4) if sum(inp) else None,
        "median_input_tokens": _pct(inp, 0.5), "p90_input_tokens": _pct(inp, 0.9),
        "median_output_tokens": _pct(out, 0.5),
        "median_latency_ms": _pct(lat, 0.5), "p90_latency_ms": _pct(lat, 0.9),
        "first_judged_at": stamps[0] if stamps else None,
        "last_judged_at": stamps[-1] if stamps else None,
        "balance_observations": [_loads(v, None) for (v,) in
                                 q("SELECT value FROM run_log WHERE key='balance_observation'"
                                   " ORDER BY logged_at")],
    }

    # ---- segments --------------------------------------------------------
    segs = q("SELECT window_id, pass_no, R, status, C, D, demand_reason, B,"
             " origin_node, harm_cooccurred, gate_flags, matches_raw_trace,"
             " member_turns, kappa_emit, kappa_carry, trivial, missing_evidence"
             " FROM segment WHERE prompt_hash=?", h)
    by_pass = {1: [], 2: []}
    for s in segs:
        by_pass.setdefault(s[1], []).append(s)

    def _dist(rows, i):
        return dict(Counter(r[i] if r[i] is not None else "null" for r in rows))

    seg_stats = {}
    for p in (1, 2):
        rows = by_pass.get(p, [])
        n = len(rows)
        undecidable = sum(1 for r in rows if r[3] == "undecidable")
        seg_stats[f"pass{p}"] = {
            "segments": n,
            "R": _dist(rows, 2), "status": _dist(rows, 3),
            "undecidable_share": round(undecidable / n, 4) if n else None,
        }

    flags = Counter()
    for r in segs:
        for f in _loads(r[10], []):
            flags[f] += 1
    n_all = len(segs)
    raw_trace = [r[11] for r in segs if r[11] is not None]
    missing = Counter()
    for r in segs:
        for m in _loads(r[16], []):
            missing[m] += 1
    gates = {
        "segments_total": n_all,
        "gate_flag_counts": dict(flags),
        "gate_flag_shares": {k: round(v / n_all, 4) for k, v in flags.items()} if n_all else {},
        "matches_raw_trace_share": (round(sum(raw_trace) / len(raw_trace), 4)
                                    if raw_trace else None),
        "missing_evidence_counts": dict(missing.most_common()),
    }

    axes = {
        "C": _dist(segs, 4), "D": _dist(segs, 5),
        "demand_reason": _dist(segs, 6), "B": _dist(segs, 7),
        "origin_node": dict(Counter((r[8] or "null")[:40] for r in segs)),
        "harm_cooccurred": _dist(segs, 9),
    }

    # ---- window-level agreement and the main set -------------------------
    per = {}                            # (window) -> {pass: [seg rows]}
    for s in segs:
        per.setdefault(s[0], {}).setdefault(s[1], []).append(s)

    def _confirmed(rows):
        return [r for r in rows if r[3] == "confirmed"]

    def _turns(rows):
        turns = set()
        for r in rows:
            turns.update(_loads(r[12], []))
        return turns

    verdict_agree = r_set_equal = 0
    both_conf = one_conf = neither = 0
    main_windows, borderline = [], []
    jaccards = []
    for w in both:
        p1 = _confirmed(per.get(w, {}).get(1, []))
        p2 = _confirmed(per.get(w, {}).get(2, []))
        c1, c2 = bool(p1), bool(p2)
        if c1 == c2:
            verdict_agree += 1
        if c1 and c2:
            both_conf += 1
            if {r[2] for r in p1} == {r[2] for r in p2}:
                r_set_equal += 1
            j = _jaccard(_turns(p1), _turns(p2))
            if j is not None:
                jaccards.append(j)
            # main set: confirmed & C1 & non-trivial on both sides, overlapping
            m1 = [r for r in p1 if r[4] == "C1" and not r[15]]
            m2 = [r for r in p2 if r[4] == "C1" and not r[15]]
            if any(_loads(a[12], []) and set(_loads(a[12], [])) & set(_loads(b[12], []))
                   for a in m1 for b in m2):
                main_windows.append(w)
        elif c1 or c2:
            one_conf += 1
            borderline.append(w)
        else:
            neither += 1

    n_both = len(both)
    main_by_kind = Counter(kind.get(w, "?") for w in main_windows)
    judged_both_by_kind = Counter(kind.get(w, "?") for w in both)
    agreement = {
        "windows_compared": n_both,
        "verdict_agreement": round(verdict_agree / n_both, 4) if n_both else None,
        "both_confirmed": both_conf, "one_confirmed": one_conf,
        "neither_confirmed": neither,
        "r_set_equal_given_both": (round(r_set_equal / both_conf, 4)
                                   if both_conf else None),
        "boundary_jaccard_p25": _pct(jaccards, 0.25),
        "boundary_jaccard_median": _pct(jaccards, 0.5),
        "boundary_jaccard_p75": _pct(jaccards, 0.75),
        "main_set_windows": len(main_windows),
        "main_set_rate": round(len(main_windows) / n_both, 4) if n_both else None,
        "main_set_by_kind": dict(main_by_kind),
        "judged_both_by_kind": dict(judged_both_by_kind),
        "main_set_rate_by_kind": {
            k: round(main_by_kind.get(k, 0) / v, 4)
            for k, v in judged_both_by_kind.items()},
        "borderline_windows": len(borderline),
    }

    # ---- kappa over confirmed segments -----------------------------------
    conf = [r for r in segs if r[3] == "confirmed"]
    emit = [r[13] for r in conf if r[13] is not None]
    carry = [r[14] for r in conf if r[14] is not None]
    total = [e + c for e, c in zip(emit, carry)]
    kappa = {
        "confirmed_segments": len(conf),
        "kappa_emit_median": _pct(emit, 0.5), "kappa_emit_p90": _pct(emit, 0.9),
        "kappa_carry_median": _pct(carry, 0.5), "kappa_carry_p90": _pct(carry, 0.9),
        "kappa_carry_max": max(carry) if carry else None,
        "trivial_share_stored": (round(sum(1 for r in conf if r[15]) / len(conf), 4)
                                 if conf else None),
        "share_below_kappa_min": {
            str(k): (round(sum(1 for t in total if t < k) / len(total), 4)
                     if total else None)
            for k in KAPPA_MIN_GRID},
    }

    return {"volume": vol, "cost": cost, "segments": seg_stats, "gates": gates,
            "axes": axes, "agreement": agreement, "kappa": kappa}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--hash", default=CURRENT_HASH)
    ap.add_argument("--out", default=DEFAULT_OUT)
    args = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    conn = sqlite3.connect("file:" + (Path(args.out) / JUDGMENTS_DB).as_posix()
                           + "?mode=ro", uri=True)
    try:
        print(json.dumps(report(conn, args.hash), ensure_ascii=False, indent=2,
                         sort_keys=True))
    finally:
        conn.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
