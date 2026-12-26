#!/usr/bin/env python3
"""Phase-6 assembler: candidate decisions and the existing-type instance ledger.

``assemble`` merges four read-only inputs - the phase-five discovery cards,
the candidate priority list, the phase-six prefix-rule replay and (optionally)
the bounded semantic-review decisions - into two deliverables:

``candidate_decisions.jsonl``  one row per refine candidate.  A structural hit
with an open semantic gate stays ``needs_semantic_fact``; zero real hits never
withdraws a lead-backed candidate (the rule is only ``constructed_only``);
``D-r2`` is decided strictly by the three mandated checks (decision information
already available before generation, no downstream consumer, environment unable
to present the image): all three pass -> trace_supported, only the final-state
check present -> ``retrospective_only``, anything missing -> insufficient.

``instance_ledger.jsonl``      one row per discovery lead, mapped to
``new_candidate`` / ``existing_type_instance`` / ``alias`` / ``unresolved``.
Nothing is deduplicated away; every row keeps member_event_ids, a verbatim
quote and the mapping reason.  An accepted mapping without citations is
refused (downgraded to unresolved and recorded as a violation); an alias
without a comparison basis likewise.  Leads without review stay ``lead`` -
unreviewed is never silently accepted.

CLI (paths are argument values):
    formalize_candidates.py --cards CARDS --priority PRIORITY --replay REPLAY
                            [--review DECISIONS] --out DIR
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent))

RULE_P6_A_R2 = "P6-A-r2-recompute"
RULE_P6_B_R1 = "P6-B-r1-superseded-write"
RULE_FOR_CANDIDATE = {"p5refine:A-r2": RULE_P6_A_R2, "p5refine:B-r1": RULE_P6_B_R1}

MAPPINGS = ("new_candidate", "existing_type_instance", "alias", "unresolved")
D_R2_CHECK_KEYS = ("decision_info_before_generation", "no_downstream_consumer",
                   "env_cannot_present_image")


def load_jsonl(path) -> list[dict]:
    text = Path(path).read_text(encoding="utf-8") if path is not None else ""
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def replay_stats(replay_rows, rule_id):
    """{hit_rows, hit_actions, real_hit_runs, by_status} for one rule."""
    rows = [r for r in replay_rows if r.get("rule_id") == rule_id] if rule_id else []
    by_status: dict[str, int] = {}
    hit_actions, hit_runs = 0, []
    for row in rows:
        by_status[row["status"]] = by_status.get(row["status"], 0) + 1
        if row["status"] == "hits":
            hit_actions += len(row.get("hits") or [])
            hit_runs.append(row.get("run_id"))
    return {"rule_id": rule_id, "hit_rows": len(hit_runs), "real_hit_actions": hit_actions,
            "real_hit_runs": sorted(hit_runs), "by_status": by_status}


def d_r2_verdict(checks):
    """Apply the three mandated D-r2 checks.  Every check is
    ``{value: True/False/None, source_event_ids: [...]}``; unknown never counts
    as confirmed and never as absent."""
    missing = [k for k in D_R2_CHECK_KEYS if not isinstance(checks.get(k), dict)]
    if missing:
        return "insufficient", f"missing checks: {missing}"
    confirmed = {k: bool(checks[k].get("value") is True) for k in D_R2_CHECK_KEYS}
    refuted = [k for k in D_R2_CHECK_KEYS if checks[k].get("value") is False]
    if refuted:
        return "refuted", f"check explicitly contradicted by recorded evidence: {refuted}"
    unsourced = [k for k in D_R2_CHECK_KEYS
                 if confirmed[k] and not checks[k].get("source_event_ids")
                 and not str(checks[k].get("note") or "").strip()]
    if unsourced:
        return "insufficient", f"confirmed checks without event sources or scan note: {unsourced}"
    if all(confirmed.values()):
        return "passed", "all three checks confirmed with event sources"
    if confirmed["no_downstream_consumer"] and not any(
            confirmed[k] for k in D_R2_CHECK_KEYS if k != "no_downstream_consumer"):
        return "retrospective_only", ("only the final-state consumer check is evidenced; "
                                      "real-time decidability not established")
    return "insufficient", ("some checks unconfirmed: "
                            + ", ".join(k for k, ok in confirmed.items() if not ok))


def _violations_for_review(row, review):
    """Accept/alias gating: accepted needs citations, alias needs a basis."""
    violations = []
    mapping = review.get("mapping")
    if mapping not in MAPPINGS:
        violations.append({"kind": "unknown_mapping", "detail": str(mapping)})
        review = dict(review, mapping="unresolved")
    if review.get("accept") and mapping in ("new_candidate", "existing_type_instance"):
        if not row["member_event_ids"] or not row["quote"]:
            violations.append({"kind": "missing_citation",
                               "detail": "accepted rows need member_event_ids and a verbatim quote"})
            review = dict(review, mapping="unresolved", accept=False)
    if mapping == "alias" and not (review.get("alias_of") and review.get("alias_basis")):
        violations.append({"kind": "alias_without_basis",
                           "detail": "an alias needs alias_of plus a comparison basis"})
        review = dict(review, mapping="unresolved")
    return review, violations


def ledger_row(card_row, covered_by, review):
    lead_id = card_row["candidate_id"]
    lead_review = review.get(lead_id) if isinstance(review.get(lead_id), dict) else {}
    row = {"lead_id": lead_id, "run_id": card_row.get("run_id"),
           "task_id": card_row.get("task_id"),
           "discovery_status": card_row.get("discovery_status"),
           "evidence_status": card_row.get("evidence_status"),
           "member_event_ids": list(card_row.get("member_event_ids") or []),
           "quote": (card_row.get("evidence") or [{}])[0].get("quote"),
           "waste": card_row.get("waste"),
           "mapping": None, "mapping_reason": None, "candidate_refine_id": None,
           "existing_type_id": None, "review_status": "lead", "violations": []}
    if covered_by.get(lead_id):
        row["mapping"] = "new_candidate"
        row["candidate_refine_id"] = covered_by[lead_id]
        row["mapping_reason"] = f"covered by refine candidate {covered_by[lead_id]}"
    else:
        row["mapping"] = "unresolved"
        row["mapping_reason"] = "not covered by a refine candidate; kept as a lead"
    if lead_review:
        merged, violations = _violations_for_review(row, lead_review)
        row["violations"] = violations
        row["mapping"] = merged.get("mapping", row["mapping"])
        row["mapping_reason"] = merged.get("reason") or row["mapping_reason"]
        row["existing_type_id"] = merged.get("existing_type_id")
        if merged.get("alias_of"):
            row["existing_type_id"] = merged.get("alias_of")
        row["review_status"] = "accepted" if merged.get("accept") and \
            row["mapping"] != "unresolved" else "reviewed"
    return row


def decide_candidate(prio_row, replay_rows, d_checks, gate_rows=None):
    refine_id = prio_row["refine_id"]
    rule = RULE_FOR_CANDIDATE.get(refine_id)
    stats = replay_stats(replay_rows, rule)
    gate_rows = gate_rows or []
    row = {"refine_id": refine_id, "name": prio_row.get("name"),
           "parent_class": prio_row.get("parent_class"),
           "disposition": prio_row.get("disposition"),
           "graph_status": prio_row.get("graph_status"),
           "evidence_status": "trace_supported" if prio_row.get("lead_ids") else "insufficient",
           "decision": prio_row.get("disposition"), "rule": None, "rule_status": None,
           "d_r2": None, "lead_ids": list(prio_row.get("lead_ids") or []),
           "decision_reason": prio_row.get("disposition_reason")}
    if rule is not None:
        if stats["real_hit_actions"] > 0:
            stats["gates_resolved"] = sum(1 for g in gate_rows if g.get("resolved"))
            stats["gates_confirmed"] = sum(1 for g in gate_rows if g.get("confirmed"))
        row["rule"] = stats
        if stats["real_hit_actions"] > 0:
            if gate_rows and len(gate_rows) == stats["real_hit_actions"] \
                    and all(g.get("resolved") for g in gate_rows) \
                    and all(g.get("confirmed") for g in gate_rows):
                row["graph_status"] = "executable_prefix_rule"
                row["rule_status"] = "real_hits_confirmed_by_review"
                row["decision_reason"] = ("结构命中全部经定向复核确认等价；语义事实由复核以事件指针供给，"
                                          "规则升级为 executable_prefix_rule + trace_supported")
            elif gate_rows and all(g.get("resolved") for g in gate_rows) \
                    and all(not g.get("confirmed") for g in gate_rows):
                row["rule_status"] = "real_hits_rejected_by_review"
                row["decision_reason"] = (f"全部 {len(gate_rows)} 个结构命中被复核否决（非等价/不可复用）；"
                                          f"规则过生成如实记录，宽候选的真实线索不撤回")
            else:
                row["rule_status"] = "real_hits_with_open_semantic_gates"
                row["decision_reason"] = (f"结构命中 {stats['real_hit_actions']} 个，已复核 {len(gate_rows)} 个"
                                          f"（确认 {stats['gates_confirmed']}），语义门部分未闭合（partial），"
                                          f"保持 needs_semantic_fact；命中是线索不是已成立实例")
        else:
            row["rule_status"] = "constructed_only"
            row["decision_reason"] = (row["decision_reason"] or "") + \
                ("；规则无真实命中（constructed_only），宽候选的真实线索不撤回"
                 if "不撤回" not in (row["decision_reason"] or "") else "")
    if refine_id == "p5refine:D-r2":
        verdict, reason = d_r2_verdict(d_checks or {})
        row["d_r2"] = {"verdict": verdict, "reason": reason,
                       "checks": {k: (d_checks or {}).get(k) for k in D_R2_CHECK_KEYS}}
        if verdict == "passed":
            row["evidence_status"] = "trace_supported"
            row["decision_reason"] = "D-r2 三项检查全部通过（事件级来源）；图像产物成立性可当场判定，仍无前缀规则"
        elif verdict == "retrospective_only":
            row["graph_status"] = "retrospective_only"
            row["decision_reason"] = reason
        elif verdict == "refuted":
            row["evidence_status"] = "insufficient"
            row["decision_reason"] = reason + ("；实时判定的必要条件被记录反驳，"
                                               "该线索实例不成立，宽候选本身保持 needs_semantic_fact")
        else:
            row["evidence_status"] = "insufficient"
            row["decision_reason"] = reason
    return row


def assemble(cards_path, priority_path, replay_path, review_path=None, out_dir=None) -> dict:
    cards = load_jsonl(cards_path)
    priority = load_jsonl(priority_path)
    replay_rows = load_jsonl(replay_path)
    review_rows = load_jsonl(review_path)
    covered_by: dict[str, str] = {}
    for prio in priority:
        for lead_id in prio.get("lead_ids") or []:
            covered_by[lead_id] = prio["refine_id"]
    review_by_lead = {r.get("lead_id"): r for r in review_rows
                      if r.get("lead_id") and r.get("mapping")}
    d_checks_by_lead = {r.get("lead_id"): r for r in review_rows
                        if r.get("lead_id") and r.get("kind") == "d_r2_checks"}
    review_by_candidate = {r.get("candidate_id"): r for r in review_rows
                           if r.get("candidate_id") and r.get("kind") == "d_r2_checks"}
    gates_by_candidate: dict[str, list] = {}
    for r in review_rows:
        if r.get("kind") == "gate_resolution" and r.get("candidate_id"):
            gates_by_candidate.setdefault(r["candidate_id"], []).append(r)
    d_checks = None
    for prio in priority:
        if prio["refine_id"] == "p5refine:D-r2":
            for lead_id in prio.get("lead_ids") or []:
                candidate_review = d_checks_by_lead.get(lead_id) or {}
                if candidate_review.get("kind") == "d_r2_checks":
                    d_checks = candidate_review.get("d_r2_checks")
    decisions = [decide_candidate(p, replay_rows, d_checks, gates_by_candidate.get(p["refine_id"]))
                 for p in priority]
    ledger = [ledger_row(c, covered_by, review_by_lead) for c in cards]
    violations = [{"lead_id": row["lead_id"], **v} for row in ledger for v in row["violations"]]
    summary = {"cards": len(cards), "candidates": len(decisions), "leads_total": len(ledger),
               "violations": len(violations),
               "by_mapping": {}}
    for row in ledger:
        summary["by_mapping"][row["mapping"]] = summary["by_mapping"].get(row["mapping"], 0) + 1
    if out_dir is not None:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        for name, rows in (("candidate_decisions.jsonl", decisions),
                           ("instance_ledger.jsonl", ledger),
                           ("violations.jsonl", violations)):
            with open(out / name, "w", encoding="utf-8", newline="\n") as handle:
                for row in rows:
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        inputs = {"cards": str(cards_path), "priority": str(priority_path),
                  "replay": str(replay_path), "review": str(review_path)}
        (out / "inputs.json").write_text(json.dumps(inputs, ensure_ascii=False, indent=2) + "\n",
                                         encoding="utf-8")
    return summary


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cards", required=True, help="phase-five candidate_cards.jsonl (read-only)")
    parser.add_argument("--priority", required=True, help="phase-five candidate_priority.jsonl (read-only)")
    parser.add_argument("--replay", required=True, help="phase-six prefix_replay.jsonl")
    parser.add_argument("--review", default=None, help="bounded review decisions.jsonl (optional)")
    parser.add_argument("--out", required=True, help="output directory")
    args = parser.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")
    summary = assemble(args.cards, args.priority, args.replay, args.review, args.out)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
