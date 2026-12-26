"""Build the intent-judge request pool for one trace (copied from pilot-e-1126).

Changes vs the pilot: the index path and batch are arguments, structural
facts are not computed here (the label-0 frame excludes final-1127's replay
hits at sampling/scoring time), and an optional E-positive unit list lets the
same graph build attempt the rescue case for E positives the product send
path skipped (same _build_records_case as pilot rescue_e.py).
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import sys
import time
import traceback
from pathlib import Path

import pilot_lib as L

HERE = Path(__file__).resolve().parent
WORK = L.DATA / "intent"


def family_of(checks):
    parts = []
    if "ASK" in checks:
        parts.append("ASK")
    if "E3" in checks:
        parts.append("E3")
    if any(c.startswith("L") for c in checks):
        parts.append("L")
    if any(c.startswith("Q") for c in checks):
        parts.append("Q")
    return "+".join(parts) or "none"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("trace")
    ap.add_argument("--batch", required=True)
    ap.add_argument("--index", required=True)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--no-facts", action="store_true",
                    help="skip structural facts (all non-silent candidates are semantic)")
    ap.add_argument("--epos-units", type=Path,
                    help="file with E-positive units of this trace (one per line)")
    a = ap.parse_args()
    trace = a.trace
    batch = a.batch
    out = WORK / "requests" / batch / f"{trace}.jsonl.gz"
    summ = WORK / "pool" / batch / f"{trace}.json"
    if out.exists() and summ.exists() and not a.force:
        print("skip", trace, flush=True)
        return
    t0 = time.time()
    L.setup_env(WORK / "scratch",
                cache_db=WORK / "cache.sqlite",
                call_log=WORK / "logs" / "calls.jsonl")
    os.environ["RQ1_E_READONLY_SKIP"] = "0"
    from src.engine.detection.redundancy.judge import (
        IntentJudge,
        StructuralJudge,
        _call_effect_and_resources,
        _own_results,
    )
    from src.engine.detection.redundancy.recall import Candidate
    from src.engine.detection.redundancy.chain import extract_chain
    from src.engine.detection.redundancy.e_scope import candidate_scope_reason
    from src.engine.modeling.graph.nodes import is_silent_reply
    from src.engine.modeling.graph.queries import GraphIndex

    index = json.loads(Path(a.index).read_text(encoding="utf-8"))["index"]
    graph = L.build_graph(trace, index)
    t_graph = time.time()
    idx = GraphIndex(graph)
    model = L.build_intent_model(graph)
    t_model = time.time()
    provider = L.make_provider()
    if a.no_facts:
        facts = {}
        structural_judge = StructuralJudge(facts)
    else:
        from src.engine.detection.redundancy.structural_facts import compute_structural_facts
        facts = compute_structural_facts(graph)
        structural_judge = StructuralJudge(facts)
    nodes = sorted(
        (node for node in idx.nodes_of_kind("tool_execution", "llm_decision")
         if not is_silent_reply(node)),
        key=lambda node: (node.when_start, node.node_id),
    )
    items = []
    skipped = {"structural": 0, "empty_text": 0}
    for order, node in enumerate(nodes):
        if structural_judge.judge_or_abstain(node.node_id) is not None:
            skipped["structural"] += 1
            continue
        if node.kind == "llm_decision" and not (node.what or "").strip():
            skipped["empty_text"] += 1
            continue
        candidate = Candidate(
            node_id=node.node_id,
            resource_cost=0,
            evidence={
                "what": node.what or "",
                "kind": node.kind,
                "entity_keys": dict(node.entity_keys or {}),
            },
            category="goal_inflation",
        )
        # build_case returns None for a non-None scope reason and the reason
        # depends only on the node, so skip those chains here: same rows,
        # much less chain walking (pilot behaviour unchanged).
        if candidate_scope_reason(candidate) is not None:
            skipped["scope"] = skipped.get("scope", 0) + 1
            continue
        try:
            chain = extract_chain(graph, node.node_id, idx=idx)
        except Exception:
            skipped["extract_failed"] = skipped.get("extract_failed", 0) + 1
            continue
        items.append((order, candidate, chain))
    t_items = time.time()

    judge = IntentJudge(provider, model)
    judge.prepare_many([(order, chain, cand) for order, cand, chain in items])
    t_prepare = time.time()

    rows = []
    for order, candidate, chain in items:
        try:
            case = judge.build_case(chain, candidate, order)
        except Exception:
            case = None
        if case is None:
            skipped["no_case"] = skipped.get("no_case", 0) + 1
            continue
        node = idx.node(candidate.node_id)
        try:
            effect, _resources = _call_effect_and_resources(node)
        except Exception:
            effect = "unknown"
        try:
            own = [dict(x) for x in _own_results(model, node)]
        except Exception:
            own = []
        unit = IntentJudge._unit_call_id(case, model)
        if not unit:
            keys = node.entity_keys or {}
            unit = keys.get("call_id") or keys.get("agent_message_unit") or candidate.node_id
        checks = [str(c) for c in case.checks]
        rows.append({
            "unit": unit,
            "node_id": candidate.node_id,
            "node_kind": node.kind,
            "order": order,
            "session": IntentJudge._candidate_keys(candidate, chain).get("session_id")
            or str(getattr(chain.target, "session_id", "") or ""),
            "cutoff": chain.target_when_start,
            "checks": checks,
            "family": family_of(checks),
            "trigger": case.trigger,
            "effect": effect,
            "own_result": own,
            "chars": len(json.dumps(case.request, ensure_ascii=False)),
            "request": case.request,
        })

    # Rescue: E positives the product path kept out of the pool.  Same
    # _build_records_case call as pilot rescue_e.py.
    rescued = 0
    have_units = {r["unit"] for r in rows}
    if a.epos_units and a.epos_units.exists():
        wanted = [u.strip() for u in a.epos_units.read_text(encoding="utf-8-sig").split() if u.strip()]
        by_call = {}
        for node in idx.nodes_of_kind("tool_execution"):
            cid = (node.entity_keys or {}).get("call_id")
            if cid:
                by_call[cid] = node
        for unit in wanted:
            if not unit or unit in have_units:
                continue
            node = by_call.get(unit)
            if node is None:
                print("NO NODE", unit, flush=True)
                continue
            candidate = Candidate(
                node_id=node.node_id, resource_cost=0,
                evidence={"what": node.what or "", "kind": node.kind,
                          "entity_keys": dict(node.entity_keys or {})},
                category="goal_inflation",
            )
            try:
                chain = extract_chain(graph, node.node_id, idx=idx)
            except Exception:
                traceback.print_exc()
                continue
            keys = IntentJudge._candidate_keys(candidate, chain)
            session = keys.get("session_id") or str(getattr(chain.target, "session_id", "") or "")
            model.prepare_records([(session, chain.target_when_start)], provider)
            try:
                case = judge._build_records_case(chain, candidate, 0)
            except Exception:
                traceback.print_exc()
                case = None
            if case is None:
                print("NO CASE", unit, flush=True)
                continue
            try:
                effect, _ = _call_effect_and_resources(node)
            except Exception:
                effect = "unknown"
            try:
                own = [dict(x) for x in _own_results(model, node)]
            except Exception:
                own = []
            checks = [str(c) for c in case.checks]
            rows.append({
                "unit": unit, "node_id": node.node_id, "node_kind": node.kind,
                "order": 0, "session": session, "cutoff": chain.target_when_start,
                "checks": checks, "family": family_of(checks), "trigger": case.trigger,
                "effect": effect, "own_result": own,
                "chars": len(json.dumps(case.request, ensure_ascii=False)),
                "request": case.request, "trace": trace, "rescue": True,
            })
            have_units.add(unit)
            rescued += 1
            print("rescued", unit[-24:], checks, effect, flush=True)

    out.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(out, "wt", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    timings = {
        "graph": round(t_graph - t0, 1),
        "model": round(t_model - t_graph, 1),
        "items": round(t_items - t_model, 1),
        "prepare": round(t_prepare - t_items, 1),
        "cases": round(time.time() - t_prepare, 1),
        "total": round(time.time() - t0, 1),
    }
    summ.parent.mkdir(parents=True, exist_ok=True)
    summ.write_text(json.dumps({
        "trace": trace,
        "batch": batch,
        "nodes": len(graph.nodes),
        "candidates": len(nodes),
        "semantic_items": len(items),
        "pool_units": len(rows),
        "rescued": rescued,
        "pool_units_by_effect": {e: sum(1 for r in rows if r["effect"] == e)
                                 for e in ("read", "write", "outward", "unknown")},
        "skipped": skipped,
        "record_requests": model.checklist_request_count,
        "record_cache_hits": model.checklist_cache_hit_count,
        "record_failures": len(model.new_checklist_failures),
        "seconds": round(time.time() - t0, 1),
        "timings": timings,
    }, ensure_ascii=False), encoding="utf-8")
    print("done", trace, "pool", len(rows), "rescued", rescued,
          "secs", round(time.time() - t0, 1), flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.exit(1)
