"""Build requests only for a given unit list of one trace.

Fallback for traces whose full pool build is too heavy in time or memory.
Same graph/model/provider/records path as build_trace; each requested unit is
built with _build_records_case (the pilot rescue call), so E positives outside
e_scope still get a request.  Units not in the list are not enumerated.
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
    ap.add_argument("--units", required=True, type=Path)
    ap.add_argument("--mode", choices=("case", "rescue", "auto"), default="case")
    ap.add_argument("--out-suffix", default="")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    trace = a.trace
    out = WORK / "requests" / a.batch / f"{trace}{a.out_suffix}.jsonl.gz"
    summ = WORK / "pool" / a.batch / f"{trace}{a.out_suffix}.json"
    if out.exists() and summ.exists() and not a.force:
        print("skip", trace, flush=True)
        return
    t0 = time.time()
    L.setup_env(WORK / "scratch", cache_db=WORK / "cache.sqlite",
                call_log=WORK / "logs" / "calls.jsonl")
    os.environ["RQ1_E_READONLY_SKIP"] = "0"
    from src.engine.detection.redundancy.judge import (
        IntentJudge,
        _call_effect_and_resources,
        _own_results,
    )
    from src.engine.detection.redundancy.recall import Candidate
    from src.engine.detection.redundancy.chain import extract_chain
    from src.engine.modeling.graph.queries import GraphIndex

    index = json.loads(Path(a.index).read_text(encoding="utf-8"))["index"]
    graph = L.build_graph(trace, index)
    idx = GraphIndex(graph)
    model = L.build_intent_model(graph)
    provider = L.make_provider()
    judge = IntentJudge(provider, model)
    wanted = [u.strip() for u in a.units.read_text(encoding="utf-8-sig").split() if u.strip()]
    by_key = {}
    for kind in ("tool_execution", "llm_decision"):
        for node in idx.nodes_of_kind(kind):
            keys = node.entity_keys or {}
            key = keys.get("call_id") or keys.get("agent_message_unit")
            if key:
                by_key[key] = node
    rows = []
    missing = []
    for unit in wanted:
        node = by_key.get(unit)
        if node is None:
            missing.append(unit)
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
            missing.append(unit)
            continue
        keys = IntentJudge._candidate_keys(candidate, chain)
        session = keys.get("session_id") or str(getattr(chain.target, "session_id", "") or "")
        model.prepare_records([(session, chain.target_when_start)], provider)
        try:
            if a.mode == "rescue":
                case = judge._build_records_case(chain, candidate, 0)
            elif a.mode == "auto":
                # Same order as build_trace: the normal case first, and the
                # records fallback only when the product path yields nothing
                # (e_scope / open_authorization / no_change), i.e. the pilot
                # rescue case.
                case = judge.build_case(chain, candidate, 0)
                if case is None:
                    model.prepare_records([(session, chain.target_when_start)], provider)
                    case = judge._build_records_case(chain, candidate, 0)
            else:
                case = judge.build_case(chain, candidate, 0)
        except Exception:
            traceback.print_exc()
            case = None
        if case is None:
            missing.append(unit)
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
    out.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(out, "wt", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    summ.parent.mkdir(parents=True, exist_ok=True)
    summ.write_text(json.dumps({
        "trace": trace, "batch": a.batch, "mode": "units-only",
        "wanted": len(wanted), "pool_units": len(rows),
        "missing": missing, "record_requests": model.checklist_request_count,
        "record_failures": len(model.new_checklist_failures),
        "seconds": round(time.time() - t0, 1),
    }, ensure_ascii=False), encoding="utf-8")
    print("done", trace, "units", len(wanted), "rows", len(rows),
          "missing", len(missing), "secs", round(time.time() - t0, 1), flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.exit(1)
