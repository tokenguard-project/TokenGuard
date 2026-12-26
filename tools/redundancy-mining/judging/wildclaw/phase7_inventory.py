#!/usr/bin/env python3
"""Phase-7 availability audit: do the real materials already carry B-r1 / E-r2
/ F-r1 members, and are the prefix fields this phase needs actually present?

Read-only over the phase-one frozen bundle, the phase-five candidate products
and the phase-six review products.  The directed index reuses the phase-six
fact extractors (``targeted_patterns.extract_facts`` / ``build_graph``) as the
candidate-card event patterns; occurrences are availability probes with event
pointers, never instances.  Per family exactly one of three states is
reported - ``real_candidate`` (review-confirmed members exist), ``fields_missing``
(behaviour present but no confirmed member and decisive prefix fields absent)
or ``no_behavior`` - plus the field gaps that remain semantic.

CLI (paths are argument values):
    phase7_inventory.py --data P1 --phase5 P5 --phase6 P6 --out OUT [--local-trace DIR]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

if __package__ is None or __package__ == "":
    for _sib in (Path(__file__).resolve().parent, Path(__file__).resolve().parents[2] / "mining" / "wildclaw"):
        if str(_sib) not in sys.path:
            sys.path.insert(0, str(_sib))

import evidence  # noqa: E402
import targeted_patterns as tp  # noqa: E402

FAMILIES = {"B-r1": "p5refine:B-r1", "E-r2": "p5refine:E-r2", "F-r1": "p5refine:F-r1"}
AVAILABILITY = ("real_candidate", "fields_missing", "no_behavior")
DECISIONS = ("reuse_real_trace", "run_natural_scenarios", "blocked")

F_R1_MISSING_FIELDS = ("search.scope", "fetch.range", "consumer.range_used")

# Error contracts that name a callable premise.  ``not found`` is the shell's
# own contract; the modality contract covers recorded tool rejections.  An
# unmatched failure is counted as an unknown-contract gap, never silenced.
NOT_FOUND_RE = tp.NOT_FOUND_RE
MODALITY_RE = re.compile(r"\b(?:model|assistant)\b[^\n]{0,40}?does not support "
                         r"(images?|audio|video|files?)", re.IGNORECASE)
WIDEN_RE = re.compile(r"\bfind\s+/(?:\s|$)|\bgrep\b[^\n;|]*\s-r\b|\bls\s+-R\b")


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_jsonl(path: Path) -> list[dict]:
    text = path.read_text(encoding="utf-8") if path.exists() else ""
    return [json.loads(line) for line in text.splitlines() if line.strip()]


# --- members from the phase-six products -----------------------------------------------------


def load_members(phase6_dir: Path) -> tuple[dict[str, list[dict]], dict[str, list[dict]]]:
    """(confirmed, rejected) member rows per family, joined from the formalized
    instance ledger and the review decisions.  Every row keeps the candidate id
    and the member event pointers; nothing is deduplicated away."""
    ledger = _load_jsonl(Path(phase6_dir) / "formalized" / "instance_ledger.jsonl")
    decisions = {r.get("lead_id"): r for r in _load_jsonl(Path(phase6_dir) / "review6" / "decisions.jsonl")
                 if r.get("kind") == "instance" and r.get("lead_id")}
    confirmed: dict[str, list[dict]] = {f: [] for f in FAMILIES}
    rejected: dict[str, list[dict]] = {f: [] for f in FAMILIES}
    for row in ledger:
        family = next((f for f, refine in FAMILIES.items() if row.get("candidate_refine_id") == refine), None)
        if family is None:
            continue
        review = decisions.get(row.get("lead_id"), {})
        accepted = row.get("review_status") == "accepted" and review.get("accept") is True
        member = {"lead_id": row.get("lead_id"), "run_id": row.get("run_id"),
                  "task_id": row.get("task_id"), "refine_id": row.get("candidate_refine_id"),
                  "member_event_ids": list(row.get("member_event_ids") or []),
                  "quote": row.get("quote"), "review_reason": review.get("reason")}
        (confirmed if accepted else rejected)[family].append(member)
    return confirmed, rejected


# --- directed index: availability probes with event pointers ---------------------------------


def index_run(events: list[dict]) -> dict:
    """B/E/F mechanism occurrences in one run, structure only.  Each occurrence
    carries its event ids; sufficiency, diagnosis value and target equivalence
    stay semantic and are recorded as limitations."""
    facts = tp.extract_facts(events)
    graph = tp.build_graph(events)
    results_by_call = {r["call_id"]: r for r in graph["results"]}
    actions = graph["actions"]

    pairs = [{"path": f["value"]["path"],
              "earlier_event_id": f["value"]["earlier_event_id"],
              "later_event_id": f["value"]["later_event_id"]}
             for f in facts if f["kind"] == "supersedes"]

    trips = []
    unknown_contract_failures = 0
    for result in graph["results"]:
        if result["success"] is not False:
            continue
        error_text = result["error_text"] or ""
        match = NOT_FOUND_RE.search(error_text)
        premise_kind, identity = ("missing_binary", match.group(1)) if match else (None, None)
        if premise_kind is None:
            modal = MODALITY_RE.search(error_text)
            if modal:
                premise_kind, identity = "modality_unsupported", modal.group(1)
        if premise_kind is None:
            unknown_contract_failures += 1
            continue
        first_trip = next((a for a in actions if a["call_id"] == result["call_id"]), None)
        if first_trip is None:
            continue
        redo = next((a for a in actions
                     if a["sequence"] > result["sequence"] and a["tool"] == "Bash"
                     and a["command"] and not tp._references(a["command"], identity)), None)
        trips.append({"premise": {"kind": premise_kind, "identity": identity},
                      "first_trip_event_id": first_trip["event_id"],
                      "result_event_id": result["event_id"],
                      "redo_without_premise": redo["event_id"] if redo else None})

    widenings = []
    for action in actions:
        if action["tool"] != "Bash" or not action["command"] or not WIDEN_RE.search(action["command"]):
            continue
        prior_evidence = [a["event_id"] for a in actions
                          if a["sequence"] < action["sequence"]
                          and (results_by_call.get(a["call_id"], {}).get("success") is True)]
        widenings.append({"widen_event_id": action["event_id"], "command": action["command"],
                          "prior_evidence_event_ids": prior_evidence})

    coverage_unknown = sum(1 for f in facts
                           if f["kind"] == "coverage" and f["confidence"] == "unknown")
    return {"B": {"superseded_write_pairs": len(pairs), "pairs": pairs},
            "E": {"contract_failures": len(trips), "zero_output_trips": trips,
                  "unknown_contract_failures": unknown_contract_failures},
            "F": {"widen_after_evidence": len(widenings), "widenings": widenings,
                  "coverage_unknown_actions": coverage_unknown,
                  "limitations": ["narrow-evidence sufficiency and widening increment are semantic; "
                                  "command-scope coverage has no structural field"]},
            "E_contracts_unknown": unknown_contract_failures}


# --- field gaps ------------------------------------------------------------------------------


def _canonical_tool(tool_name):
    return tp._canonical_tool(tool_name)


def field_gaps(family: str, members: list[dict], events_loader, run_index: dict) -> list[str]:
    """``run_index`` is the family's own totals shape from per_run_totals_shape."""
    gaps = []
    if family == "B-r1":
        data_write_visible = False
        for member in members:
            events = events_loader(member["run_id"]) if member["run_id"] else []
            by_id = {e["event_id"]: e for e in events}
            for eid in member["member_event_ids"]:
                event = by_id.get(eid)
                if event is None or _canonical_tool(event.get("tool_name")) not in ("Write", "Edit"):
                    continue
                args = (event.get("payload") or {}).get("arguments") or {}
                path = args.get("file_path") or args.get("path") or ""
                # a Write to a source script is development iteration, not the
                # batch data write whose supersession B-r1 needs to observe
                if path and not tp.SOURCE_EXT_RE.search(str(path)):
                    data_write_visible = True
        if not data_write_visible:
            gaps.append("confirmed members' batch data writes stay unobserved: two members write "
                        "inside exec scripts and one writes only source scripts; no write-tool "
                        "artifact ledger exists for data files, so the superseded-write prefix rule "
                        "cannot see the supersession")
    elif family == "E-r2":
        if run_index.get("unknown_contract_failures"):
            gaps.append(f"{run_index['unknown_contract_failures']} failed results match no error "
                        f"contract (e.g. http-method 405/404); premise identity stays unextractable")
        gaps.append("cheap-preflight availability and first-trip diagnostic intent have no structural "
                    "field; they stay semantic gates")
    elif family == "F-r1":
        gaps.append(f"{run_index.get('coverage_unknown_actions', 0)} command-scope actions have "
                    f"undeterminable coverage; missing trace fields: {', '.join(F_R1_MISSING_FIELDS)}")
    return gaps


# --- audit ------------------------------------------------------------------------------------


def _events_loader(data):
    def load(run_id):
        try:
            return evidence.load_run(data, run_id)["events"]
        except Exception:  # unreadable member run: gap derivation degrades, audit continues
            return []
    return load


def _index_bundle(data) -> tuple[dict, dict[str, dict], list[str]]:
    handoff = evidence.load_handoff(data)
    allowlist = sorted(handoff["content"].get("allowlist", []))
    load = _events_loader(data)
    per_run = {}
    problems = []
    for run_id in allowlist:
        try:
            per_run[run_id] = index_run(load(run_id))
        except Exception as exc:
            problems.append(f"run {run_id[:8]}: index failed: {exc}")
    totals = {"B": 0, "E": 0, "F": 0}
    for f in totals:
        key = {"B": "superseded_write_pairs", "E": "contract_failures", "F": "widen_after_evidence"}[f]
        totals[f] = sum(per_run[r][f][key] for r in per_run)
    return handoff, per_run, totals, problems


def index_scenario_runs(runs_dir) -> dict:
    """Index completed phase-seven scenario runs as a SEPARATE layer: their
    mechanism occurrences prove triggerability only and never count as
    real-trace instances (plan §5 evidence layering)."""
    runs_dir = Path(runs_dir)
    layer = {"indexed_runs": 0, "skipped": [],
             "note": "scenario-run occurrences are mechanism probes only; "
                     "they never enter real-trace candidate support",
             "families": {f: {"occurrences": 0} for f in FAMILIES}}
    if not runs_dir.is_dir():
        layer["skipped"].append(f"scenario runs directory not readable: {runs_dir}")
        return layer
    for result_path in sorted(runs_dir.glob("runs/*/result.json")):
        try:
            record = json.loads(result_path.read_text(encoding="utf-8"))
            events_file = result_path.parent / "response_events.jsonl"
            events = _load_jsonl(events_file)
            index = index_run(events)
        except Exception as exc:
            layer["skipped"].append(f"{result_path.parent.name}: {exc}")
            continue
        if record.get("trace_status") != "completed":
            layer["skipped"].append(f"{result_path.parent.name}: trace_status="
                                    f"{record.get('trace_status')!r} (not scored)")
            continue
        layer["indexed_runs"] += 1
        family = record.get("family")
        key = {"B-r1": "B", "E-r2": "E", "F-r1": "F"}.get(family)
        if key is None:
            continue
        occurrences = {"B": "superseded_write_pairs", "E": "contract_failures",
                       "F": "widen_after_evidence"}[key]
        layer["families"][family]["occurrences"] += index[key][occurrences]
    return layer


def audit(data, phase5_dir, phase6_dir, local_trace=None, scenario_runs=None) -> dict:
    """Build the source-decision payload; raises on unusable inputs (the caller
    decides how to report blocked)."""
    data, phase5_dir, phase6_dir = Path(data), Path(phase5_dir), Path(phase6_dir)
    handoff, per_run, totals, problems = _index_bundle(data)
    confirmed, rejected = load_members(phase6_dir)
    load = _events_loader(data)
    run_index = {f: per_run_totals_shape(per_run, f.split("-")[0]) for f in FAMILIES}

    families = {}
    for family in FAMILIES:
        idx_key = family.split("-")[0]
        occurrences = totals[idx_key]
        members = confirmed[family]
        gaps = field_gaps(family, members, load, run_index[family])
        if members:
            availability = "real_candidate"
        elif (rejected[family] or occurrences) and gaps:
            availability = "fields_missing"
        else:
            availability = "no_behavior"
        families[family] = {
            "availability": availability,
            "confirmed_members": members,
            "rejected_members": rejected[family],
            "index_occurrences": occurrences,
            "index_detail": {rid: per_run[rid][idx_key] for rid in sorted(per_run)
                             if any(per_run[rid][idx_key].get(k)
                                    for k in ("superseded_write_pairs", "contract_failures",
                                              "widen_after_evidence"))},
            "field_gaps": gaps,
        }

    any_confirmed = any(families[f]["confirmed_members"] for f in FAMILIES)
    decision = "reuse_real_trace" if any_confirmed else "run_natural_scenarios"
    reasons = []
    for family in FAMILIES:
        n = len(families[family]["confirmed_members"])
        if n:
            reasons.append(f"{family}: {n} review-confirmed member(s) in the phase-six ledger")
        elif families[family]["availability"] == "fields_missing":
            reasons.append(f"{family}: behaviour present but no confirmed member; fields missing")
        else:
            reasons.append(f"{family}: no related behaviour indexed")
    if problems:
        reasons.extend(problems)

    for family in FAMILIES:
        supplement = {"needed": False, "reason": ""}
        if families[family]["confirmed_members"]:
            if family in ("B-r1", "F-r1"):
                supplement = {"needed": True, "reason":
                              "real bundle has no necessary-behaviour hard negative of this form; "
                              "a natural-scenario pair may supplement it (optional, gate-controlled)"}
            else:
                supplement = {"needed": True, "reason":
                              "one real boundary negative exists; further scenarios only if the "
                              "review reopens the boundary (optional, gate-controlled)"}
        else:
            supplement = {"needed": True, "reason":
                          "no confirmed member: a natural-scenario pair is the only way to probe "
                          "this mechanism (gate-controlled)"}
        families[family]["scenario_supplement"] = supplement

    payload_files = {
        "candidate_cards.jsonl": Path(phase5_dir) / "candidate_cards.jsonl",
        "candidate_priority.jsonl": Path(phase5_dir) / "candidate_priority.jsonl",
        "decisions.jsonl": Path(phase6_dir) / "review6" / "decisions.jsonl",
        "instance_ledger.jsonl": Path(phase6_dir) / "formalized" / "instance_ledger.jsonl",
        "prefix_replay.jsonl": Path(phase6_dir) / "replay" / "prefix_replay.jsonl",
    }
    files_hashes = {}
    for name, path in payload_files.items():
        if path.exists():
            files_hashes[name] = _sha256_file(path)
        else:
            reasons.append(f"missing phase5/6 product: {path}")
            decision = "blocked"

    local = {"provided": False, "indexed_files": 0}
    if local_trace is not None:
        local_dir = Path(local_trace)
        if not local_dir.is_dir():
            decision = "blocked"
            reasons.append(f"local trace directory not readable: {local_dir}")
            local = {"provided": True, "readable": False, "indexed_files": 0}
        else:
            indexed = 0
            for path in sorted(local_dir.glob("*.jsonl")):
                try:
                    events = _load_jsonl(path)
                    index_run(events)
                    indexed += 1
                except Exception as exc:
                    reasons.append(f"local trace {path.name}: not indexable ({exc})")
            local = {"provided": True, "readable": True, "indexed_files": indexed}

    runs_layer = {"indexed_runs": 0, "families": {f: {"occurrences": 0} for f in FAMILIES},
                  "note": "no scenario runs directory supplied"}
    if scenario_runs is not None:
        runs_layer = index_scenario_runs(scenario_runs)

    return {"decision": decision,
            "reasons": reasons,
            "inputs": {"phase1_dir": str(data), "phase5_dir": str(phase5_dir),
                       "phase6_dir": str(phase6_dir),
                       "handoff_content_sha256": handoff["content_sha256"],
                       "files": files_hashes},
            "bundle": {"allowlist_runs": len(per_run)},
            "local_trace": local,
            "scenario_runs": runs_layer,
            "families": families,
            "scenario_gate": {"auto_run_full_package": decision == "run_natural_scenarios",
                              "rationale": ("real materials already carry reviewable members: "
                                            "review them first; scenarios only supplement missing "
                                            "hard negatives or fields"
                                            if decision == "reuse_real_trace" else
                                            "no sourceable members: enable the natural scenario "
                                            "package to probe the mechanisms")}}


def per_run_totals_shape(per_run, family):
    """Family index totals across runs, in the shape ``field_gaps`` reads."""
    key = {"B": "superseded_write_pairs", "E": "contract_failures",
           "F": "widen_after_evidence"}[family]
    detail_key = {"B": "pairs", "E": "zero_output_trips", "F": "widenings"}[family]
    return {key: sum(per_run[r][family][key] for r in per_run),
            detail_key: [x for r in sorted(per_run) for x in per_run[r][family][detail_key]],
            "unknown_contract_failures": sum(per_run[r]["E"]["unknown_contract_failures"]
                                             for r in per_run) if family == "E" else 0,
            "coverage_unknown_actions": sum(per_run[r]["F"]["coverage_unknown_actions"]
                                            for r in per_run) if family == "F" else 0,
            "limitations": ["per-run limitations preserved in index_detail"]}


def run_audit(data, phase5, phase6, out, local_trace=None, scenario_runs=None) -> dict:
    """audit() with blocked-reporting: unusable inputs produce a ``blocked``
    payload with reasons instead of an exception."""
    out = Path(out)
    try:
        summary = audit(data, phase5, phase6, local_trace, scenario_runs)
    except Exception as exc:
        summary = {"decision": "blocked",
                   "reasons": [f"input unusable: {type(exc).__name__}: {exc}"],
                   "inputs": {"phase1_dir": str(data), "phase5_dir": str(phase5),
                              "phase6_dir": str(phase6), "handoff_content_sha256": None,
                              "files": {}},
                   "bundle": {"allowlist_runs": None},
                   "local_trace": {"provided": local_trace is not None, "indexed_files": 0},
                   "scenario_runs": {"indexed_runs": 0,
                                     "families": {f: {"occurrences": 0} for f in FAMILIES},
                                     "note": "inputs unusable"},
                   "families": {}, "scenario_gate": {"auto_run_full_package": False,
                                                     "rationale": "inputs unusable"}}
    out.mkdir(parents=True, exist_ok=True)
    (out / "source_decision.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", required=True, help="phase-one bundle directory (read-only)")
    parser.add_argument("--phase5", required=True, help="phase-five output directory (read-only)")
    parser.add_argument("--phase6", required=True, help="phase-six output directory (read-only)")
    parser.add_argument("--out", required=True, help="phase-seven output directory")
    parser.add_argument("--local-trace", default=None,
                        help="optional readable directory of local Claude Code traces")
    parser.add_argument("--scenario-runs", default=None,
                        help="optional phase-seven scenario run directory (indexed as a separate layer)")
    args = parser.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")
    summary = run_audit(args.data, args.phase5, args.phase6, args.out, args.local_trace,
                        args.scenario_runs)
    print(json.dumps({k: summary[k] for k in ("decision", "reasons", "bundle", "local_trace")},
                     ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
