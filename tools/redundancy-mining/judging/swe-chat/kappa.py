"""Turn a judge's redundant-segment verdict into money.

An LLM cannot count tokens, so the judge never reports cost -- it reports
which turns belong to a redundant segment, and this module turns that into
money. Every number here is recomputable from the bundle, which is the whole
reason this does not live in the model.

Only assistant_response events carry measured token counts; tool_use,
tool_result and assistant_thinking carry zeros there and only a char_count.
So |b| is measured where it can be and estimated at char_count / DIVISOR
elsewhere. The self-check (--self-check) exists to find out whether DIVISOR
is honest, and replacing it is mandatory if it is not.

The other half is carry cost, which no prior work measures: a redundant read
at turn 10 of a 60-turn session is re-sent with every later model call until
a context reset evicts it, so |b| is multiplied by the number of later calls.

Read-only on the bundle, always mode=ro. Standard library plus `bundle`;
nothing else.

Usage::

    py -3.13 kappa.py --window <window_id> --turns 12,15,18
    py -3.13 kappa.py --self-check --sessions 200 [--seed N] [--db PATH]

Output is stable-key JSON on stdout.
"""
from __future__ import annotations

import argparse
import functools
import json
import random
import sqlite3
import threading
import sys
from pathlib import Path

HERE = Path(__file__).parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
from bundle import (Event, AGENT_TURN_TYPES, NOISE_TURN_TYPES, DEFAULT_DB,
                    open_bundle, load_window, load_session, agent_events_for_turns,
                    is_context_reset)

# Measured, not assumed: regressing the corpus's own recorded context sizes on
# accumulated characters gives 1 token per 2.35 chars (see _affine_fit). The
# protocol's provisional 4.0 came from English prose; this corpus is code and
# JSON tool payloads, which tokenise far worse.
DIVISOR = 2.35
KAPPA_MIN_DEFAULT = 200
KAPPA_MIN_GRID = (0, 200, 1000, 5000)
CACHE_RATES = (1.0, 0.1)

# Per-session event lists are cached because 12,607 windows sit on 4,800
# sessions; loading a session once per window throws most of the work away.
# The connection lives in a module-level holder rather than in the cache key
# so the cache stays stable across calls on one bundle; switching to a
# different connection clears the cache (same pattern as evidence.py).
_holder: list[sqlite3.Connection] = []


@functools.lru_cache(maxsize=256)
def _session_events(session_id: str) -> tuple[Event, ...]:
    return tuple(load_session(_holder[0], session_id))


def _load_session(conn: sqlite3.Connection, session_id: str) -> list[Event]:
    if not _holder or _holder[0] is not conn:
        _session_events.cache_clear()
        _holder.clear()
        _holder.append(conn)
    return list(_session_events(session_id))


def _member_key(ev: Event) -> tuple:
    """Fields identifying one transcript row across separate window/session loads."""
    return (ev.turn, ev.turn_type, ev.content, ev.tool_call_id)


def segment_size(events: list[Event], *, divisor: float = DIVISOR) -> float:
    """Estimated tokens a redundant segment contributes to one context build.

    assistant_response carries measured output_tokens; the other agent-side
    types in this corpus carry only a char_count, so they are estimated at
    char_count / divisor. Everything is measured or estimated, never both.
    """
    total = 0.0
    for ev in events:
        if ev.turn_type == "assistant_response":
            total += ev.output_tokens
        else:
            total += ev.char_count / divisor
    return total


def count_after(session_events: list[Event], last_member: Event) -> tuple[int, bool]:
    """How many later assistant_response calls re-pay the segment, and whether
    a context reset stopped the count (truncated=True).

    Counts only assistant_response, only after the segment's last member event,
    only in the same session. The count is stopped by the first context reset
    at or after that point -- after a reset the segment is no longer in context
    and stops being paid for. last_member is located by its transcript fields,
    not by object identity, because kappa() hands over a window Event while
    session_events holds separately-loaded session rows.
    """
    key = _member_key(last_member)
    start = -1
    for i, ev in enumerate(session_events):
        if _member_key(ev) == key:
            start = i
    if start < 0:
        return 0, False
    n = 0
    for ev in session_events[start + 1:]:
        if is_context_reset(ev):
            return n, True
        if ev.turn_type == "assistant_response":
            n += 1
    return n, False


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
def kappa(conn: sqlite3.Connection, window_id: str, member_turns: list[int], *,
          divisor: float = DIVISOR, kappa_min: int = KAPPA_MIN_DEFAULT) -> dict:
    """Cost of one redundant segment: emit cost plus carry cost.

    κ_emit is the segment's own size (measured where possible, estimated
    elsewhere). κ_carry multiplies it by the number of assistant_response
    calls that follow within the same session until the first context reset
    evicts the segment. Both the raw-token (r=1.0) and cache-price (r=0.1)
    readings of the carry are reported, never one alone. trivial_at keeps the
    whole sensitivity curve reportable so any other threshold stays
    recomputable from the stored κ values.
    """
    window_events = load_window(conn, window_id)
    if not window_events:
        raise ValueError(f"no events for window {window_id}")
    session_id = window_events[0].session_id
    session_events = _load_session(conn, session_id)
    member = agent_events_for_turns(window_events, member_turns)

    emit = segment_size(member, divisor=divisor)
    if member:
        n_after, truncated = count_after(session_events, member[-1])
    else:
        n_after, truncated = 0, False
    carry = emit * n_after
    total = emit + carry

    n_measured = sum(1 for ev in member if ev.turn_type == "assistant_response")
    return {
        "kappa_emit": emit,
        "kappa_carry": carry,
        "kappa_carry_cost_1_0": carry * CACHE_RATES[0],
        "kappa_carry_cost_0_1": carry * CACHE_RATES[1],
        "n_after": n_after,
        "n_member_events": len(member),
        "n_measured": n_measured,
        "n_estimated": len(member) - n_measured,
        "trivial": total < kappa_min,
        "trivial_at": {k: total < k for k in KAPPA_MIN_GRID},
        "reset_truncated": truncated,
    }


def _percentile(sorted_vals: list[float], p: float) -> float:
    """Linear-interpolation percentile of an ascending list (numpy default)."""
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    rank = p * (len(sorted_vals) - 1)
    lo = int(rank)
    frac = rank - lo
    return sorted_vals[lo] * (1 - frac) + sorted_vals[lo + 1] * frac


@_synchronised
def dimension_check(conn: sqlite3.Connection, session_ids: list[str], *,
                    divisor: float = DIVISOR) -> dict:
    """Calibrate DIVISOR against the measured context sizes the corpus itself
    records.

    Every assistant_response row carries input_tokens + cache_read_input_tokens
    -- the measured size of the context that call actually saw. Compare the
    estimated running total of everything preceding it against that size and
    report the distribution of the ratio. The running total resets to zero at
    every context reset (without that, every long session reads as a wild
    overestimate); non-noise events accumulate at char_count / divisor, except
    assistant_response, which contributes its measured output_tokens because
    that is what enters the context. suggested_divisor = divisor * median_ratio
    centres the ratio on 1.
    """
    ratios, xs, ys = [], [], []
    for session_id in session_ids:
        running = raw = 0.0
        for ev in _load_session(conn, session_id):
            if is_context_reset(ev):
                running = raw = 0.0
                continue
            if ev.turn_type in NOISE_TURN_TYPES:
                continue
            if ev.turn_type == "assistant_response":
                measured = ev.input_tokens + ev.cache_read_input_tokens
                if measured > 0:
                    ratios.append(running / measured)
                    if raw > 0:
                        xs.append(raw)
                        ys.append(float(measured))
                running += ev.output_tokens
                raw += ev.output_tokens
            else:
                running += ev.char_count / divisor
                raw += ev.char_count
    ratios.sort()
    if not ratios:
        return {"n": 0, "p25": None, "median": None, "p75": None,
                "suggested_divisor": None, "fit": None}
    return {"n": len(ratios), "p25": _percentile(ratios, 0.25),
            "median": _percentile(ratios, 0.50), "p75": _percentile(ratios, 0.75),
            # Kept for continuity with the protocol's original wording, but see
            # _affine_fit: this number is the wrong correction to apply.
            "suggested_divisor": divisor * _percentile(ratios, 0.50),
            "fit": _affine_fit(xs, ys)}


def _affine_fit(xs: list[float], ys: list[float]) -> dict | None:
    """Least squares of measured context on raw accumulated chars.

    The pure-ratio calibration above is not a safe basis for changing DIVISOR,
    and following it would have overstated every cost we report. Measured over
    150 sessions, context size is affine in accumulated characters:

        measured = 43,303 + chars / 2.35        (R^2 = 0.73, n = 615)

    That intercept is the per-call fixed load -- system prompt, tool schemas,
    project instructions -- which is paid on every call no matter what any
    segment did. Folding it into the divisor is what the pure ratio does: it
    drove the recommendation to 1.49, and applying that would have inflated
    every kappa by about 58% while leaving the spread nearly as wide
    (ratio p25-p75 0.45-1.11, versus 0.87-1.29 under the affine model).

    kappa measures the *marginal* cost of a segment, so it takes the slope and
    must never take the intercept: no segment causes the fixed load.
    """
    n = len(xs)
    if n < 30:
        return None
    mx, my = sum(xs) / n, sum(ys) / n
    denom = sum((x - mx) ** 2 for x in xs)
    if denom <= 0:
        return None
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / denom
    intercept = my - slope * mx
    ss_tot = sum((y - my) ** 2 for y in ys)
    ss_res = sum((y - (intercept + slope * x)) ** 2 for x, y in zip(xs, ys))
    fitted = sorted((intercept + slope * x) / y for x, y in zip(xs, ys))
    return {"n": n, "intercept_tokens": intercept,
            "chars_per_token": (1.0 / slope) if slope else None,
            "r_squared": (1 - ss_res / ss_tot) if ss_tot else None,
            "fitted_ratio_median": _percentile(fitted, 0.50),
            "fitted_ratio_p25": _percentile(fitted, 0.25),
            "fitted_ratio_p75": _percentile(fitted, 0.75)}


def _sample_session_ids(conn: sqlite3.Connection, n: int,
                        seed: int | None) -> list[str]:
    rows = conn.execute("SELECT DISTINCT session_id FROM event").fetchall()
    ids = [r[0] for r in rows]
    if seed is not None:
        random.Random(seed).shuffle(ids)
    return ids[:n]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--db", default=DEFAULT_DB, help="candidate bundle (read-only)")
    ap.add_argument("--divisor", type=float, default=DIVISOR)
    ap.add_argument("--window", help="window_id whose member turns to price")
    ap.add_argument("--turns", help="comma-separated member turn numbers, e.g. 12,15,18")
    ap.add_argument("--self-check", action="store_true",
                    help="calibrate DIVISOR against measured context sizes")
    ap.add_argument("--sessions", type=int, default=200,
                    help="sessions to sample for --self-check")
    ap.add_argument("--seed", type=int, default=None,
                    help="seeded sample for --self-check")
    args = ap.parse_args(argv)
    # The corpus is full of CJK and the Windows console default (GBK) raises
    # UnicodeEncodeError mid-print; reconfigure stdout to UTF-8.
    sys.stdout.reconfigure(encoding="utf-8")
    conn = open_bundle(args.db)
    if args.self_check:
        ids = _sample_session_ids(conn, args.sessions, seed=args.seed)
        check = dimension_check(conn, ids, divisor=args.divisor)
        out = {"self_check": check, "sessions_requested": args.sessions,
               "sessions_used": len(ids), "seed": args.seed,
               "divisor": args.divisor}
        print(json.dumps(out, ensure_ascii=False, indent=2, sort_keys=True))
        return 0
    if not args.window:
        ap.error("--window (with --turns) or --self-check is required")
    if not args.turns:
        ap.error("--turns is required with --window")
    turns = [int(t) for t in args.turns.split(",") if t.strip()]
    result = kappa(conn, args.window, turns, divisor=args.divisor)
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
