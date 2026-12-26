"""Gate that stops an LLM redundancy judge from inventing findings.

The judge reads a rendered window and reports redundant segments. This module
runs before anything reaches the main table: every claim must be traceable to
text the judge was actually shown, and every field must be legal, so a
hallucinated finding becomes a mechanical failure -- downgrade or reject --
instead of a plausible row in the results.

Three outcomes, and the difference matters:

- downgrade  -- evidence does not support the claim. Force R="R0" and
  status="undecidable", keep the row, flag it.
- reject     -- the record is malformed. The caller re-issues the API call;
  nothing is stored.
- flag only  -- recorded and counted, no change to the verdict.

Read-only on the bundle. Stdlib plus `bundle` and `evidence`.

Usage::

    py -3.13 check.py --pack <evidence-json-path> --result <judge-json-path>
"""
from __future__ import annotations

import argparse
import json
import re
import string
import sys
from pathlib import Path

HERE = Path(__file__).parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
from bundle import (Event, DEFAULT_DB, AGENT_TURN_TYPES, agent_events_for_turns,
                    open_bundle, load_window)
from evidence import EvidencePack

GATE_FLAGS = ("evidence_unmatched", "turns_out_of_window", "non_agent_turn",
              "span_fixed", "lexicon_leak", "crosses_user_turn",
              "exemption_coerced_c1", "status_derived")

R_VALUES       = ("R1", "R2", "R3", "R4", "R0", "R4_undecidable", "NOT_REDUNDANT")
CONFIRMED_R    = ("R1", "R2", "R3", "R4")
UNDECIDABLE_R  = ("R0", "R4_undecidable")
C_VALUES       = ("C1", "C2", "C3")
D_VALUES       = ("D1", "D2", "D3")
DEMAND_REASONS = ("ambiguity", "requirement_change", "user_directed", "other")
EXEMPTION      = ("yes", "no", "na")
MISSING_EVIDENCE = ("no_downstream_visible", "session_truncated",
                    "no_acceptance_signal", "supersession_ambiguous",
                    "cost_unattributable", "segmentation_mixed",
                    "pure_reasoning_unobservable")
BANNED_MECHANISM_WORDS = ("redundan", "repetit", "repeat", "loop", "retry",
                          "retri", "drift", "rework", "idle", "冗余", "重复",
                          "循环", "重试", "空转", "返工", "漂移")

_QUOTE_MAP = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"', "`": "'"})
_PUNCT = string.punctuation + string.whitespace


def normalise(text: str) -> str:
    """Fold a quote so equality of the results means the words match.

    Whitespace runs become one space, the curly quotes and backtick become
    their ASCII equivalents, leading/trailing punctuation and whitespace are
    stripped, and the result is casefolded.
    """
    text = "" if text is None else str(text)
    text = text.translate(_QUOTE_MAP)
    text = re.sub(r"\s+", " ", text)
    return text.strip(_PUNCT).casefold()


def _is_int_list(v) -> bool:
    """A list of ints. bools are ints in Python and excluded on purpose."""
    return (isinstance(v, list)
            and all(isinstance(x, int) and not isinstance(x, bool) for x in v))


def check_segment(pack: EvidencePack, events: list[Event], seg: dict) -> dict:
    """Validate one judged segment; returns the corrected copy plus verdicts.

    Never mutates `seg`.
    """
    flags: list[str] = []
    reject_reasons: list[str] = []
    rejected = downgraded = False
    out = dict(seg)

    # 1 -- evidence is real: the judge may only quote text it was shown. The
    # rendering truncates, so match against what the judge read, not the raw
    # trace; demanding a raw match would reject honest quotes of truncated text.
    ev_norm = normalise(seg.get("evidence", ""))
    if ev_norm not in normalise(pack.user_message):
        flags.append("evidence_unmatched")
        downgraded = True
    # Separately, does the quote exist in the untruncated stream? Not a gate --
    # it quantifies what the truncation costs us.
    raw_norm = normalise(" ".join(ev.content for ev in events))
    matches_raw_trace = ev_norm in raw_norm

    mt = seg.get("member_turns")
    mt_ok = _is_int_list(mt) and len(mt) > 0
    window_turns = {ev.turn for ev in events}

    # 2 -- every member turn exists in the window.
    if mt_ok and any(t not in window_turns for t in mt):
        flags.append("turns_out_of_window")
        downgraded = True

    # 3 -- every member turn that exists in the window must resolve to at least
    # one agent-side event. Turn numbers are not unique (an assistant_thinking
    # routinely shares one with a tool_result or a user_prompt), so the test is
    # existence, not exclusivity. A turn absent from the window is check 2's
    # call, not this one's.
    if mt_ok:
        in_window = [t for t in mt if t in window_turns]
        if in_window and not agent_events_for_turns(events, in_window):
            flags.append("non_agent_turn")
            downgraded = True

    # 4 -- span must equal [min, max] of the members; correct and flag.
    if mt_ok:
        expect = [min(mt), max(mt)]
        if out.get("span_range") != expect:
            out["span_range"] = expect
            flags.append("span_fixed")

    # 5 -- the record is well-formed. Format errors reject. One semantic slip
    # is repaired instead: exemption_expired == "yes" means the exemption
    # lapsed, which puts the blame back on the agent, so C2/C3 is coerced to C1.
    if out.get("exemption_expired") == "yes" and out.get("C") in ("C2", "C3"):
        out["C"] = "C1"
        flags.append("exemption_coerced_c1")

    R = out.get("R"); C = out.get("C"); D = out.get("D"); B = out.get("B")
    status = out.get("status")
    if R not in R_VALUES:
        rejected = True; reject_reasons.append(f"R={R!r} not in R_VALUES")
    if C not in C_VALUES:
        rejected = True; reject_reasons.append(f"C={C!r} not in C_VALUES")
    if D not in D_VALUES:
        rejected = True; reject_reasons.append(f"D={D!r} not in D_VALUES")
    if B != "B0":
        rejected = True; reject_reasons.append(f"B={B!r} != 'B0'")
    # status is a pure function of R, so it is derived rather than rejected on.
    # Measured in the 4-window preflight: the judge reads "confirmed" as "I am
    # confident in this call" and pairs it with NOT_REDUNDANT, which threw away
    # every otherwise-sound segment -- 18 parse failures out of 8 calls. Asking a
    # model for a field the harness can compute buys nothing and costs a whole
    # retry cycle when it slips. The disagreement is still worth counting, so it
    # becomes a flag; the prompt now states the mapping as well.
    derived = ("confirmed" if R in CONFIRMED_R
               else "refuted" if R == "NOT_REDUNDANT"
               else "undecidable" if R in UNDECIDABLE_R else None)
    if derived is None:
        rejected = True; reject_reasons.append(f"R={R!r} has no status mapping")
    else:
        if status != derived:
            flags.append("status_derived")
        out["status"] = derived

    dr = out.get("demand_reason")
    if dr is not None and dr not in DEMAND_REASONS:
        rejected = True; reject_reasons.append(f"demand_reason={dr!r} not in DEMAND_REASONS")
    if C == "C2" and dr is None:
        rejected = True; reject_reasons.append("C='C2' requires a demand_reason")
    if dr == "other" and not str(out.get("demand_reason_note") or "").strip():
        rejected = True; reject_reasons.append("demand_reason='other' needs a note")

    ex = out.get("exemption_expired")
    if ex not in EXEMPTION:
        rejected = True; reject_reasons.append(f"exemption_expired={ex!r} not in EXEMPTION")
    if C in ("C2", "C3") and ex == "na":
        rejected = True; reject_reasons.append("C2/C3 needs exemption_expired in yes/no")

    me = out.get("missing_evidence")
    if me is None:
        me = []
    if not isinstance(me, list) or not set(me) <= set(MISSING_EVIDENCE):
        rejected = True; reject_reasons.append("missing_evidence outside MISSING_EVIDENCE")

    if not _is_int_list(mt) or len(mt) == 0:
        rejected = True; reject_reasons.append("member_turns must be a non-empty list of ints")
    if not _is_int_list(out.get("evidence_turns")):
        rejected = True; reject_reasons.append("evidence_turns must be a list of ints")

    on = out.get("origin_node")
    if not (on == "agent" or on == "orchestrator"
            or (isinstance(on, str) and on.startswith("subagent:"))):
        rejected = True; reject_reasons.append(
            f"origin_node={on!r} not agent/orchestrator/subagent:*")

    # 6 -- no morphology labels in `mechanism`. The judge names what happened;
    # naming the shape is a later type-blind induction. Substring matching is
    # deliberate -- `repeated` and `repetition` must both trip. Annotation
    # only: the leak *rate* gets reported, nothing is downgraded or rejected.
    mech = seg.get("mechanism")
    mech_cf = mech.casefold() if isinstance(mech, str) else ""
    if any(w in mech_cf for w in BANNED_MECHANISM_WORDS):
        flags.append("lexicon_leak")

    # Beyond the six: a user_prompt strictly between the first and last member
    # event is an intent boundary a segment should not span. Measured, not
    # enforced -- so it must never downgrade or reject.
    if mt_ok:
        member_evs = sorted(agent_events_for_turns(events, mt),
                            key=lambda ev: ev.ordinal)
        if member_evs and any(
                ev.turn_type == "user_prompt"
                and member_evs[0].ordinal < ev.ordinal < member_evs[-1].ordinal
                for ev in events):
            flags.append("crosses_user_turn")

    if downgraded:
        out["R"] = "R0"
        out["status"] = "undecidable"

    return {"segment": out, "gate_flags": flags, "downgraded": downgraded,
            "rejected": rejected, "reject_reasons": reject_reasons,
            "matches_raw_trace": matches_raw_trace}


def check_window(pack: EvidencePack, events: list[Event], result: dict) -> dict:
    """Validate the window envelope, then each segment. A rejection anywhere
    rejects the whole window."""
    flags: list[str] = []
    reasons: list[str] = []
    rejected = False
    segs_in = result.get("segments")
    if not isinstance(segs_in, list):
        rejected = True
        reasons.append("segments must be a list")
        segs_in = []

    segs_out = []
    for seg in segs_in:
        checked = check_segment(pack, events, seg)
        # The per-segment gate flags and matches_raw_trace ride along on the
        # segment itself. judge_llm.py only calls check_window, and both are
        # columns it has to store: gate_flags is the audit trail for every
        # downgrade, and matches_raw_trace is how we quantify what the 34-event
        # truncation costs us. Returning them only from check_segment would have
        # left both columns silently NULL for the whole run.
        segs_out.append({**checked["segment"],
                         "gate_flags": checked["gate_flags"],
                         "matches_raw_trace": checked["matches_raw_trace"]})
        flags.extend(checked["gate_flags"])
        if checked["rejected"]:
            rejected = True
            reasons.extend(checked["reject_reasons"])

    # A call that found nothing and one that failed silently must not look
    # alike in the database.
    if len(segs_in) == 0 and not (result.get("no_redundancy_reason") or "").strip():
        rejected = True
        reasons.append("segments empty requires a non-empty no_redundancy_reason")

    unique = []
    for f in flags:
        if f not in unique:
            unique.append(f)
    return {"segments": segs_out, "gate_flags": unique,
            "rejected": rejected, "reject_reasons": reasons}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pack", required=True, help="evidence.py --json dump")
    ap.add_argument("--result", required=True, help="judge result JSON")
    ap.add_argument("--db", default=DEFAULT_DB, help="candidate bundle (read-only)")
    args = ap.parse_args(argv)
    # CJK corpus + Windows GBK console raises UnicodeEncodeError mid-print.
    sys.stdout.reconfigure(encoding="utf-8")
    with open(args.pack, encoding="utf-8") as f:
        dump = json.load(f)
    with open(args.result, encoding="utf-8") as f:
        result = json.load(f)
    meta = dump.get("meta", {})
    pack = EvidencePack(window_id=meta["window_id"], blocks=dump.get("blocks", {}),
                        order=tuple(meta.get("block_order", ())),
                        user_message=dump["user_message"], meta=meta)
    conn = open_bundle(args.db)
    try:
        events = load_window(conn, pack.window_id)
    finally:
        conn.close()
    report = check_window(pack, events, result)
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
