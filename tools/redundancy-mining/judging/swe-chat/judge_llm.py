"""The loop that spends money: turns the 12,607-window domain into judged
segments. One window, one call; two passes per window -- pass_no=1 at temp
0.0, pass_no=2 at 0.3 with the non-event blocks shuffled by
seed=int(wid[:8],16) so a resumed run reproduces pass 2. Idempotence is
load-bearing: PK (window_id, pass_no, prompt_hash) with INSERT OR REPLACE and
a pre-call skip of existing rows. All storage is judge_store.py's, all network
judge_api.py's; here are the loop, the guards and the CLI.

Usage:
    py -3.13 judge_llm.py --preflight 20 [--seed N]
    py -3.13 judge_llm.py --run --max-calls 500
    py -3.13 judge_llm.py --resume-drill
    py -3.13 judge_llm.py --report
"""

from __future__ import annotations
import argparse, concurrent.futures, json, random, sqlite3, sys, time
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
from judge_api import (PROTOCOL_VERSION, MODEL, ApiError, resolve_key, prompt_hash,
                       user_message, call_judge, balance)
from judge_store import (open_store, already_judged, select_domain, write_call,
                         write_segments, write_parse_failure, log, summary,
                         DEFAULT_OUT, JUDGMENTS_DB)
from evidence import open_bundle, build_pack, DEFAULT_DB
from bundle import load_window
import check as check_mod
import kappa as kappa_mod

PASSES, TEMP = (1, 2), {1: 0.0, 2: 0.3}
MAX_ATTEMPTS, BALANCE_EVERY, FLOOR = 3, 100, 2.0
DOMAIN_WINDOWS = 12607
# Errors that mean the run cannot continue: the account is unusable (ApiError
# covers 4xx and exhausted retries) or the balance floor tripped (RuntimeError).
# Anything else belongs to one window and must not take the other 25,000 down.
FATAL_ERRORS = (ApiError, RuntimeError)


def _throttle(rps):
    """Token bucket, burst 1: acquire() blocks so rps permits/sec go out."""
    rate, tokens, at = max(rps, 1e-9), 1.0, time.monotonic()
    def acquire():
        nonlocal tokens, at
        while True:
            now = time.monotonic()
            tokens = min(1.0, tokens + (now - at) * rate)
            at = now
            if tokens >= 1.0:
                tokens -= 1.0
                return
            time.sleep((1.0 - tokens) / rate)
    return acquire


def _load_json(raw):
    s = raw.strip()
    if s.startswith("```"):
        s = s.strip("`")
        s = s[4:] if s.startswith("json") else s
    return json.loads(s)


def _balance(key, conn, floor, counter=0, force=False):
    """Observe and log the balance; abort below floor. None when not due."""
    if not force and counter % BALANCE_EVERY:
        return None
    obs = balance(key)
    obs["at_call"] = counter
    log(conn, "balance_observation", obs)
    if not obs["is_available"]:
        raise RuntimeError(f"abort: account unavailable at call {counter}")
    if obs["total_cny"] < floor:
        raise RuntimeError(f"abort: {obs['total_cny']:.2f} CNY < floor {floor:.2f}")
    return obs


def _buckets(domain, judged, h):
    pairs = [(w, p) for w, _k in domain for p in PASSES]
    todo = [(w, p, h) for w, p in pairs if (w, p) not in judged]
    return todo, len(pairs) - len(todo)


def _preflight(conn, n, seed):
    """n in-domain windows, stratified to >= 4 controls, seeded."""
    domain = select_domain(conn)
    controls = [w for w, k in domain if k == "control"]
    others = [w for w, k in domain if k != "control"]
    rng = random.Random(seed)
    rng.shuffle(controls); rng.shuffle(others)
    pick = controls[:min(4, len(controls))] + others[:max(0, n - min(4, len(controls)))]
    rng.shuffle(pick)
    return [(w, None) for w in pick]


def _call(w, p, h, temp, resp, raw, retries, parse_ok, rejected, extra=None):
    row = {"window_id": w, "pass_no": p, "prompt_hash": h,
           "protocol_version": PROTOCOL_VERSION, "model": MODEL,
           "temperature": temp, "judged_at": datetime.now(timezone.utc).isoformat(),
           "latency_ms": resp["latency_ms"], "input_tokens": resp["input_tokens"],
           "output_tokens": resp["output_tokens"],
           "cache_hit_tokens": resp["cache_hit_tokens"],
           "n_retries": retries, "parse_ok": parse_ok, "rejected": rejected,
           "n_segments": 0, "raw_response": raw}
    row.update(extra or {})
    return row


def _segments(conn, pack, segs):
    meta = pack.meta
    out = []
    for seg in segs:
        k = kappa_mod.kappa(conn, pack.window_id, seg["member_turns"])
        seg = {**seg, **{kk: k[kk] for kk in
                         ("kappa_emit", "kappa_carry", "kappa_carry_cost_1_0",
                          "kappa_carry_cost_0_1", "n_after", "trivial", "trivial_at")}}
        for f, v in (("session_id", meta.get("session_id")), ("repo_id", meta.get("repo_id")),
                     ("agent", meta.get("agent")), ("model_stamp", meta.get("model")),
                     ("first_timestamp", meta.get("first_timestamp")),
                     ("last_timestamp", meta.get("last_timestamp"))):
            seg.setdefault(f, v)
        out.append(seg)
    return out


def _run_one(db, key, w, p, h):
    """One window/pass. Own read-only bundle conn -- SQLite conns are not
    thread-safe. Never raises for a judge-side failure, only to stop the run."""
    conn = open_bundle(db)
    try:
        events = load_window(conn, w)
        seed = int(w[:8], 16) if p == 2 else None
        failures = []                       # (attempt, reason, raw) audits
        for attempt in range(1, MAX_ATTEMPTS + 1):
            pack = build_pack(conn, w, shuffle_seed=seed)
            resp = call_judge(key, user_message(pack.user_message), temperature=TEMP[p])
            raw = resp["content"]
            try:
                result = _load_json(raw)
            except ValueError as exc:
                failures.append((attempt, f"json: {exc}", raw))
                continue
            report = check_mod.check_window(pack, events, result)
            if report["rejected"]:
                failures.append((attempt, "rejected: " + "; ".join(report["reject_reasons"]), raw))
                continue
            break
        else:
            # Every attempt malformed: a rejected call with no segments keeps
            # the denominator honest. Downgrades were already coerced to R0.
            return {"ok": False, "failures": failures,
                    "call": _call(w, p, h, TEMP[p], resp, raw,
                                  MAX_ATTEMPTS - 1, 0, 1),
                    "segments": []}
        return {"ok": True, "failures": failures,
                "call": _call(w, p, h, TEMP[p], resp, raw, attempt - 1, 1, 0,
                              extra={"g0": result.get("g0"),
                                     "g0_evidence": result.get("g0_evidence"),
                                     "intent_checklist": result.get("intent_checklist"),
                                     "no_redundancy_reason": result.get("no_redundancy_reason"),
                                     "segmentation_note": result.get("segmentation_note"),
                                     # _call defaults this to 0 and nothing used
                                     # to override it, so 24,911 accepted calls
                                     # claimed no segments while the segment
                                     # table held 47,555.
                                     "n_segments": len(report["segments"])}),
                "segments": _segments(conn, pack, report["segments"])}
    finally:
        conn.close()


def _write(conn, w, p, h, res):
    """The main thread is the single writer of the store connection."""
    for attempt, reason, raw in res["failures"]:
        write_parse_failure(conn, w, p, h, attempt, reason, raw)
    write_call(conn, res["call"])
    if res["segments"]:
        write_segments(conn, w, p, h, res["segments"])


def _write_unjudgeable(conn, w, p, h, exc):
    """Record a window the harness could not process at all.

    Distinct from a rejected judgment: no call was billed and the judge never
    saw it. Stored as a call row anyway so `already_judged` skips it -- without
    that, every resume re-hits the same unreadable window -- with a reject
    reason that says which side failed.
    """
    reason = f"pack_build_failed: {type(exc).__name__}: {exc}"
    write_parse_failure(conn, w, p, h, 0, reason, "")
    write_call(conn, {
        "window_id": w, "pass_no": p, "prompt_hash": h,
        "protocol_version": PROTOCOL_VERSION, "model": MODEL,
        "temperature": TEMP[p], "judged_at": datetime.now(timezone.utc).isoformat(),
        "latency_ms": 0, "input_tokens": 0, "output_tokens": 0,
        "cache_hit_tokens": 0, "n_retries": 0, "parse_ok": 0, "rejected": 1,
        "reject_reasons": [reason], "n_segments": 0, "raw_response": "",
    })


def _run_loop(conn, db, key, todo, *, workers, rps, floor, max_calls=None):
    if max_calls is not None:
        todo = todo[:max_calls]
    acquire = _throttle(rps)
    completed, aborted, skipped_bad = [], None, []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        futs = {}
        for b in todo:
            acquire()
            futs[ex.submit(_run_one, db, key, *b)] = b
        seen = set()
        for fut in concurrent.futures.as_completed(futs):
            seen.add(fut)
            w, p, h = futs[fut]
            try:
                res = fut.result()
            except FATAL_ERRORS as exc:     # account or network: stop the run
                aborted = exc
                break
            except Exception as exc:        # this window only: record and go on
                # One window whose payload the reader cannot parse used to kill
                # the whole chunk -- three in a row died on a `command` that was
                # a list. The row marks the window attempted so a resume skips
                # it instead of failing on it forever.
                _write_unjudgeable(conn, w, p, h, exc)
                skipped_bad.append((w, p, f"{type(exc).__name__}: {exc}"))
                continue
            _write(conn, w, p, h, res)
            completed.append((futs[fut], res))
            try:
                _balance(key, conn, floor, counter=len(completed))
            except Exception as exc:        # the floor tripwire fired
                aborted = exc
                break
        if aborted is not None:
            # Cancel the whole queue atomically BEFORE draining. Cancelling
            # future-by-future loses a race: each blocking .result() on a
            # running call gives the workers ~10s to start four more, so the
            # "cancelled" queue runs to completion with no balance checks --
            # measured 2026-08-06, when this path spent the floor's reserve
            # and drove the account to -0.51 CNY. After the shutdown only the
            # <= workers calls already in flight remain to drain and store.
            ex.shutdown(wait=False, cancel_futures=True)
            for fut, b in futs.items():
                if fut in seen or fut.cancelled():
                    continue
                try:
                    res = fut.result()
                    _write(conn, *b, res)
                    completed.append((b, res))
                except Exception:
                    pass
    if skipped_bad:
        log(conn, "unjudgeable_windows", skipped_bad[:50])
    if aborted is not None:
        raise aborted
    return completed


def _pct(vals, p):
    vals = sorted(vals)
    if not vals:
        return None
    r = p * (len(vals) - 1)
    lo = int(r)
    return vals[lo] if lo >= len(vals) - 1 else vals[lo] + (vals[lo + 1] - vals[lo]) * (r - lo)


def _cmd_drill(conn, h, args):
    """Re-run the judged selection, assert zero new calls and no growth."""
    rows_before = conn.execute("SELECT COUNT(*) FROM judgment_call").fetchone()[0]
    todo, _skipped = _buckets(select_domain(conn), already_judged(conn, h), h)
    rows_after = conn.execute("SELECT COUNT(*) FROM judgment_call").fetchone()[0]
    ok = not todo and rows_after == rows_before
    out = {"resume_drill": "ok" if ok else "fail", "calls_issued": len(todo),
           "unjudged_windows": sorted({b[0] for b in todo})[:20] if todo else [],
           "rows_before": rows_before, "rows_after": rows_after}
    print(json.dumps(out, ensure_ascii=False, indent=2, sort_keys=True))
    return 0 if ok else 1


def _cmd_run(conn, key, h, args):
    """The billing loop for --run / --preflight; returns the summary dict."""
    if args.preflight is not None:
        domain, max_calls = _preflight(conn, args.preflight, args.seed), None
    else:
        domain, max_calls = select_domain(conn), args.max_calls
    todo, skipped = _buckets(domain, already_judged(conn, h), h)
    before = _balance(key, conn, args.floor_cny, force=True)
    t0 = time.time()
    completed = _run_loop(conn, args.db, key, todo, workers=args.workers,
                          rps=args.rps, floor=args.floor_cny, max_calls=max_calls)
    elapsed = time.time() - t0
    after = balance(key)
    after["at_call"] = len(completed)
    log(conn, "balance_observation", after)
    done = [r for _b, r in completed if r["ok"]]
    failed = [r for _b, r in completed if not r["ok"]]
    windows = len({r["call"]["window_id"] for r in done})
    out = {"windows_done": windows, "calls_issued": len(completed),
           "skipped": skipped,
           "parse_failures": sum(len(r["failures"]) for _b, r in completed),
           "rejections": len(failed), "elapsed_seconds": round(elapsed, 2),
           "balance_before_cny": before["total_cny"],
           "balance_after_cny": after["total_cny"],
           "balance_delta_cny": round(after["total_cny"] - before["total_cny"], 4)}
    if args.preflight is not None:
        inp = [r["call"]["input_tokens"] for r in done]
        out["median_input_tokens"] = _pct(inp, 0.5)
        out["p90_input_tokens"] = _pct(inp, 0.9)
        out["median_output_tokens"] = _pct([r["call"]["output_tokens"] for r in done], 0.5)
        out["p90_output_tokens"] = _pct([r["call"]["output_tokens"] for r in done], 0.9)
        per = (before["total_cny"] - after["total_cny"]) / windows if windows else None
        out["cny_per_window"] = per
        out["full_run_cny"] = per * DOMAIN_WINDOWS if per is not None else None
    return out


def main(argv=None):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=DEFAULT_OUT, help="dir holding judgments.sqlite")
    ap.add_argument("--db", default=DEFAULT_DB, help="candidate bundle (read-only)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--rps", type=float, default=2.0)
    ap.add_argument("--floor-cny", type=float, default=FLOOR)
    ap.add_argument("--max-calls", type=int, default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--preflight", type=int, default=None)
    ap.add_argument("--resume-drill", action="store_true")
    ap.add_argument("--report", action="store_true")
    # Every usage note ever written says `--run`; argparse never had it, so the
    # documented command line failed on the word that names the whole mode.
    ap.add_argument("--run", action="store_true",
                    help="judge the domain in window_id order; needs --max-calls")
    args = ap.parse_args(argv)

    modes = sum((args.report, args.preflight is not None, args.resume_drill, args.run))
    if modes > 1:
        ap.error("pick one of --report / --preflight / --resume-drill / --run")
    if args.preflight is not None and args.preflight < 4:
        ap.error("--preflight N needs N >= 4 so at least 4 controls fit")
    if (args.run or modes == 0) and args.max_calls is None:
        ap.error("--run needs --max-calls N (or --preflight / --resume-drill)")

    if args.report:
        conn = sqlite3.connect("file:" + (Path(args.out) / JUDGMENTS_DB).as_posix()
                               + "?mode=ro", uri=True)
        try:
            print(json.dumps(summary(conn), ensure_ascii=False, indent=2, sort_keys=True))
        finally:
            conn.close()
        return 0

    key = resolve_key()                     # never printed, logged or stored
    h = prompt_hash()
    conn = open_store(args.out)
    try:
        if args.resume_drill:
            return _cmd_drill(conn, h, args)
        out = _cmd_run(conn, key, h, args)
    finally:
        conn.close()
    print(json.dumps(out, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
